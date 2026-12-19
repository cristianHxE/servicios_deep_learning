import torch
import torch.nn as nn
from typing import List, Optional

ACTIVATIONS = {"ReLU": nn.ReLU,
                "LeakyReLU":nn.LeakyReLU,
                "GELU": nn.GELU}

class CreditScoringMLP(nn.Module):
    """Perceptron Multicapa para clasificacion binaria 0-bad, 1-good."""
    def __init__(self, num_features: int,
     hidden_layers: List[int],
     dropout_rate= 0.1,
     use_batch_norm: bool = True,
     activation_fn: str  ="ReLU"):
        super(CreditScoringMLP, self).__init__()

        if num_features <=0:
            raise ValueError("num_features debe ser positivo")
        if not hidden_layers or any(units <= 0 for units in hidden_layers):
            raise ValueError("hidden_layers debe ser una lista no vacia de numeros enteros positivos")
        if not (0.0<= dropout_rate<1.0):
            raise ValueError("drop_out_rate debe ser un numero entre [0,1)")
        if activation_fn not in ACTIVATIONS:
            raise ValueError(f"funcion de activacion no soportada. Opciones:{list(ACTIVATIONS)}")
        self.num_features = num_features
        self.hidden_layers_config = list(hidden_layers)
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        self.activation_fn_name = activation_fn

        activation_cls = ACTIVATIONS[activation_fn]
        layers = []
        input_size = num_features
        for  i, layer_size in enumerate(hidden_layers):
            layers.append(nn.Linear(input_size, layer_size))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(layer_size))
        
            layers.append(activation_cls())

            if dropout_rate  > 0.00:
                layers.append(nn.Dropout(dropout_rate))

            input_size = layer_size

        layers.append(nn.Linear(input_size,1))
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor)-> torch.Tensor:
        """Recibe (batch_size,num_features) y devuelve logits (batch_size,1)"""
        return self.network(x)
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Devuelve probabilidades de ambas clases [prob_bad,prob_god] en modo eval"""

        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                logits = self.forward(x)
                prob_god = torch.sigmoid(logits)
                prob_bad = 1 - prob_god
                return torch.cat([prob_bad, prob_god], dim=1)
        finally:
            if was_training:
                self.train()
    def predict(self, x: torch.Tensor, threshold:float = 0.5) -> torch.Tensor:
        """devuelve predicciones binarias (0-bad, 1-god) usando el umbral indicado"""

        probs = self.predict_proba(x)[:,1:2]
        return (probs >= threshold).int()

    def get_model_info(self) -> dict:

        "Devuelve metadatos de la arquitectura y conteo de parametros"

        return {
            "model_type":"CreditScoringMLP",
            "num_features": self.num_features,
            "dropout_rate": self.dropout_rate,
            "use_batch_norm": self.use_batch_norm,
            "activation_fn": self.activation_fn_name,
            "architecture":{
                "input_layer":self.num_features,
                "hidden_layers":self.hidden_layers_config,
                "output_layer":1
            },
        "total_parameters":sum(p.numel() for p in self.parameters()),
        "trainable_parameters":sum(p.numel() for p in self.parameters() if p.requires_grad)
        }


