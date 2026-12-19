import argparse
from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.processing.data import load_credit_data, split_credit_data
from src.processing.preprocessing import build_preprocessor
from src.training.model import CreditScoringMLP
from src.training.evaluation import (
    evaluate_model,
    evaluate_thresholds,
    format_classification_report,
    format_threshold_table,
)
import yaml
import mlflow 
import mlflow.pytorch
from mlflow.models.signature import infer_signature


def load_config(config_path: Path) -> dict:
    if not config_path.is_file():
        raise FileNotFoundError(f"No se encontro el archivo de configuracion: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg,dict):
        raise ValueError("El archivo YAML no contiene una configuracion valida.")
    return cfg

def build_optimizer(name: str, parameters, learning_rate: float=0.01, weight_decay:float = 0.0)-> torch.optim.Optimizer:
    """Construye el optimizador configurado en el YAML"""
    opt_name = name.lower()
    if opt_name == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate, weight_decay=weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    raise ValueError(f"Optimizador no soportado: '{name}'. ")

def log_pytorch_model(model: nn.Module, 
                    x_example: torch.Tensor,
                    artifact_name: str = "credit_scoring_mlp") -> None:
    """Empaqueta el modelo Pytorch en MLflow con contrato de entrada y salida (signature)"""
    model_cpu = model.to("cpu").eval()
    x_sample = x_example[0:5].detach().cpu()

    with torch.no_grad():
        y_sample = model_cpu(x_sample).numpy()

    signature = infer_signature(x_sample.numpy(), y_sample)
    torch_version = torch.__version__.split("+")[0]

    mlflow.pytorch.log_model(
        pytorch_model= model_cpu,
        name = artifact_name,
        signature= signature,
        input_example = x_sample.numpy(),
        pip_requirements=[f"torch=={torch_version}", "numpy", "scikit-learn", "pandas"]
    )


def train_one_epoch(model, loader, criterion, optimizer):
    """Recorre una vez los datos y actualiza los parametros por lote"""
    model.train()

    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()


def evaluate(model,X,y,criterion):
    model.eval()
    
    with torch.no_grad():
        logits = model(X)
        loss = criterion(logits,y)

        predictions = (logits >= 0).float()
        accuracy = (predictions == y).float().mean()

    return  {"loss": loss.item(), 
     "accuracy": accuracy.item()}

def main(config_path: Path):
    # train.py está en:
    # raíz/python/credit_scoring/src/training/train.py
    service_root = Path(__file__).resolve().parents[2]
    resolved_config = (
        config_path if config_path.is_absolute() else (service_root / config_path).resolve()
    )
    cfg = load_config(resolved_config)
    exp_cfg = cfg["experiment"]
    model_cfg= cfg["model"]
    train_cfg = cfg["training"] 
    eval_cfg = cfg["evaluation"]

    seed = train_cfg["seed"]
    epochs = train_cfg["epochs"]
    batch_size =train_cfg["batch_size"]
    learning_rate = train_cfg["learning_rate"]
    weight_decay = train_cfg.get("weight_decay",0.0)
    optimizer_name = train_cfg["optimizer"]
    log_every = train_cfg.get("log_every_epochs",25)

    patience = train_cfg.get("early_stopping_patience", 25)
    delta = train_cfg.get("early_stopping_delta", 0.0001)

    models_dir = service_root / "models"
    models_dir.mkdir(parents=True,exist_ok=True)
    preprocessor_path = models_dir / "preprocessor.joblib"
    best_model_path = models_dir / f"{exp_cfg['run_name']}.pt"


    np.random.seed(seed)
    torch.manual_seed(seed)


    repo_root = Path(__file__).resolve().parents[4]
    #Configuracion de la ruta de MLflow
    mlflow_dir = repo_root / ".mlflow"
    mlflow_dir.mkdir(parents=True, exist_ok = True) 
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_dir / 'mlflow.db'}")
    mlflow.set_experiment(exp_cfg["name"])

    #Cargar y dividir los datos (train, validation, test)
    data_path = repo_root / "datasets" / "german_credit_risk.csv"
    df = load_credit_data(data_path)
    train, validation, _test = split_credit_data(df, random_state=seed)
    
    #Separamos predictores y etiquetas
    X_train = train.drop(columns=["Risk"])
    X_validation = validation.drop(columns=["Risk"])

    y_train = train["Risk"].map({"bad":0,"good":1 })
    y_validation = validation["Risk"].map({"bad":0,"good":1})

    #Ajustamos el preprocesador solo con el entrenamiento
    preprocessor = build_preprocessor()
    X_train_array= preprocessor.fit_transform(X_train).astype(np.float32)
    joblib.dump(preprocessor, preprocessor_path)
    X_validation_array = preprocessor.transform(X_validation).astype(np.float32)


    #Conversion de los datos a tensores
    X_train_tensor = torch.from_numpy(X_train_array)
    X_validation_tensor = torch.from_numpy(X_validation_array)

    y_train_tensor = torch.from_numpy(
        y_train.to_numpy(dtype= np.float32)
        ).reshape(-1,1)

    y_validation_tensor = torch.from_numpy(
        y_validation.to_numpy(dtype= np.float32)
        ).reshape(-1,1)
   
    generator = torch.Generator().manual_seed(seed)

    #Agrupamos cada entrada con su etiqueta
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    #Si Batch Norm esta activo y el ultimo lote es 1 se elimina
    drop_last = bool(model_cfg["use_batch_norm"]) and (len(train_dataset) % batch_size == 1)
    
    train_loader = DataLoader(
        train_dataset, batch_size= batch_size,
        shuffle = True, drop_last=drop_last,
        num_workers=0, generator= generator 
    )

    #Crear el modelo, definicion de perdida y optimizador 
    model = CreditScoringMLP(num_features = X_train_tensor.shape[1],
         hidden_layers= model_cfg["hidden_layers"],
         dropout_rate = model_cfg["dropout_rate"],
         use_batch_norm=model_cfg["use_batch_norm"],
         activation_fn=model_cfg["activation_fn"]
         )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(optimizer_name, model.parameters(), learning_rate, weight_decay)

    model_info = model.get_model_info()    
    print(f"Config: {resolved_config.name}")
    print(f"Clientes de entrenamiento:{len(train_dataset)}")
    print(f"variables transformadas: {X_train_tensor.shape[1]}")
    print(f"Parametros entrenables: {model_info['trainable_parameters']}")
    print(f"Lotes por epoca: {len(train_loader)}")


    with mlflow.start_run(run_name=exp_cfg["run_name"]):
        mlflow.log_artifact(str(resolved_config),artifact_path="configs")

        mlflow.log_params({
            "seed":seed,
            "epochs":epochs,
            "batch_size":batch_size,
            "learning_rate":learning_rate,
            "optimizer":optimizer_name,
            "hidden_layers":str(model_cfg['hidden_layers']),
            "use_batch_norm":model_cfg['use_batch_norm'],
            "dropout_rate": model_cfg['dropout_rate'] ,     
            "num_features":X_train_tensor.shape[1],
            "activation_fn":model_cfg['activation_fn'],
            "trainable_parameters":model_info['trainable_parameters'],
            "weight_decay": weight_decay,
            "early_stopping_patience":patience
        })

        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0

        for epoch in range(epochs+1):
            if epoch  > 0:
                train_one_epoch(model, train_loader, criterion, optimizer,)

            validation_metrics = evaluate(model, X_validation_tensor, y_validation_tensor, criterion)
            if validation_metrics["loss"] < best_val_loss - delta:
                best_val_loss = validation_metrics["loss"]
                best_epoch = epoch
                patience_counter = 0
                torch.save(model.state_dict(), best_model_path)
            elif epoch > 0:
                patience_counter += 1
            if epoch == 0 or epoch % log_every == 0 or epoch == epochs or patience_counter >= patience:
                train_metrics = evaluate(model,X_train_tensor, y_train_tensor, criterion)

                mlflow.log_metrics({
                    "train_loss":train_metrics["loss"],
                    "validation_loss":validation_metrics["loss"],
                    "train_acc":train_metrics["accuracy"],
                    "validation_acc":validation_metrics["accuracy"]
                }, step=epoch)
                print(
                    f"Época {epoch:03d} | "
                    f"train_loss={train_metrics['loss']:.4f} | "
                    f"val_loss={validation_metrics['loss']:.4f} | "
                    f"train_acc={train_metrics['accuracy']:.3f} | "
                    f"val_acc={validation_metrics['accuracy']:.3f}"
                )
                    
            if patience_counter >= patience: 
                print(
                    f"Early stopping en epoca {epoch:03d}"
                    f"mejor epoca {best_epoch:03d}, best_val_loss = {best_val_loss:.4f} "
                )
                break
    
# Cargar los mejores pesos antes de la evaluacion final

        model.load_state_dict(torch.load(best_model_path, weights_only= True))
        mlflow.log_metrics({"best_epoch":best_epoch, "best_val_loss":best_val_loss })
        mlflow.log_artifact(str(best_model_path), artifact_path="weights")
        mlflow.log_artifact(str(preprocessor_path), artifact_path="preprocessing")
        log_pytorch_model(model, X_train_tensor, artifact_name="credit_scoring_mlp")

        val_report = evaluate_model(
            model,
            X_validation_tensor,
            y_validation_tensor,
            criterion,
            threshold=eval_cfg["threshold"],
        )
        print(format_classification_report(val_report, split_name="validacion"))

        mlflow.log_metrics(
            {
                "final_val_loss": val_report["loss"],
                "final_val_accuracy": val_report["accuracy"],
                "final_val_roc_auc": val_report["roc_auc"],
                "final_val_recall_bad": val_report["recall_bad"],
                "final_val_recall_good": val_report["recall_good"],
                "final_val_f1_bad": val_report["f1_bad"],
            }
        )

        threshold_results = evaluate_thresholds(
            model,
            X_validation_tensor,
            y_validation_tensor,
            thresholds=eval_cfg["thresholds_to_compare"],
        )
        print(format_threshold_table(threshold_results))
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = "Entrenamiento de CreditScoringMLP configurado con un YAML"
    )
    parser.add_argument(
        "--config",
        type = Path,
        default = Path("config/training/experiments/01-baseline-sgd-32-16.yaml"),
        help = "Ruta del YAML del experimento, relativa a python/credit_scoring"
    )
    args = parser.parse_args()
    main(args.config)

        