"""
Classification Model Factory and Model Definitions for ECoG Stability Project - EXP1

Factory pattern for creating multi-class classification models for the
Keyword Reading Task (KRT) using High Gamma Correlation (HG-C) features.
Uses Linear+LSTM architecture with correlation matrix inputs.

Classes: Enter, Right, Left, Up, Back, Down, SILENCE
Features: 2016 ventral-ventral correlation pairs

Author: kag
Created: 2025-01-16
Based on: src/models/exp1/models_utils.py and src/models/exp0/classification_models_utils.py
"""

import torch
import torch.nn as nn


# KRT Classification mapping - SILENCE=0, then alphabetical order (same as EXP0)
KRT_CLASS_MAPPING = {
    "SILENCE": 0,
    "Back": 1,
    "Down": 2, 
    "Enter": 3,
    "Left": 4,
    "Right": 5,
    "Up": 6
}

# Reverse mapping for evaluation
KRT_CLASS_NAMES = {v: k for k, v in KRT_CLASS_MAPPING.items()}


class LinearPlusLSTMClassificationModel(nn.Module):
    """
    Linear+LSTM-based multi-class classification model for Keyword Reading Task.
    
    Based on LinearPlusLSTMVADModel from EXP1 VAD experiments, adapted for 7-class classification.
    Uses correlation matrix features (2016D) → Linear reducer → LSTM → Classification.
    """

    def __init__(
        self, 
        nb_layer=2, 
        nb_hidden_units=256, 
        nb_electrodes=64,  # Final reduced dimension
        nb_input_features=2016,  # Input correlation features
        reducer_layers=2,
        reducer_dims=None,
        dropout=0.5, 
        nb_classes=7, 
        **kwargs
    ):
        super().__init__()
        self.nb_hidden_units = nb_hidden_units
        self.nb_layer = nb_layer
        self.nb_electrodes = nb_electrodes
        self.nb_input_features = nb_input_features
        self.dropout = dropout
        self.nb_classes = nb_classes
        self.reducer_layers = reducer_layers
        
        # Default reducer dimensions: 2016 → 256 → 64
        if reducer_dims is None:
            reducer_dims = [2016, 256, 64]
        self.reducer_dims = reducer_dims

        # Linear reducer network to map 2016 correlation features → 64
        if reducer_layers == 1:
            # Simple linear reduction
            self.reducer = nn.Linear(nb_input_features, nb_electrodes)
        else:
            # Multi-layer reduction (dynamic for any number of layers)
            layers = []
            
            # Use explicit dimensions provided by hyperparameters
            dims = reducer_dims
            if dims[0] != nb_input_features:
                raise ValueError(
                    f"First reducer_dims must match nb_input_features ({nb_input_features})"
                )
            if dims[-1] != nb_electrodes:
                raise ValueError(
                    f"Last reducer_dims must match nb_electrodes ({nb_electrodes})"
                )
            if len(dims) != reducer_layers + 1:
                raise ValueError(
                    f"reducer_dims length ({len(dims)}) must equal reducer_layers + 1 ({reducer_layers + 1})"
                )
            
            # Build layers dynamically with ReLU and dropout between intermediate layers
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                if i < len(dims) - 2:  # No activation/dropout after final layer
                    layers.append(nn.ReLU())
                    layers.append(nn.Dropout(dropout))
            
            self.reducer = nn.Sequential(*layers)

        # LSTM with batch_first=True (following VAD pattern)
        self.lstm = nn.LSTM(
            input_size=nb_electrodes,  # 64 reduced features
            hidden_size=nb_hidden_units,  # Hidden units (256)
            num_layers=nb_layer,  # Number of layers (2)
            dropout=dropout,
            batch_first=True,
        )

        # Multi-class classifier: 7 classes (KRT words + SILENCE)
        self.classifier = nn.Linear(in_features=nb_hidden_units, out_features=nb_classes)

        print(
            f"LinearPlusLSTMClassificationModel created: {nb_layer} layers, {nb_hidden_units} hidden units"
        )
        print(f" -> Input: {nb_input_features} correlation features → {reducer_dims} → LSTM")
        print(f" -> Reducer: {reducer_layers} layers, Classes: {nb_classes}, Dropout: {dropout}")

    def create_new_initial_state(self, batch_size, device="cpu", req_grad=False):
        """Create initial LSTM state (h0, c0)."""
        return (
            torch.zeros(
                self.nb_layer,
                batch_size,
                self.nb_hidden_units,
                requires_grad=req_grad,
                device=device,
            ),
            torch.zeros(
                self.nb_layer,
                batch_size,
                self.nb_hidden_units,
                requires_grad=req_grad,
                device=device,
            ),
        )

    def forward(self, x, state=None):
        """
        Forward pass for KRT classification prediction using correlation features.

        Args:
            x: Input tensor (batch_size, sequence_length, nb_input_features=2016)
            state: Optional LSTM state tuple (h, c)

        Returns:
            output: Logits (batch_size, sequence_length, nb_classes)
            new_state: Updated LSTM state
        """
        if state is None:
            device = next(self.parameters()).device
            state = self.create_new_initial_state(batch_size=x.size(0), device=device)

        # Linear reducer: 2016 correlation features → 64 reduced features
        x = self.reducer(x)  # (batch_size, seq_len, 64)

        # LSTM forward pass
        x, new_state = self.lstm(x, state)

        # Classification layer
        output = self.classifier(x)  # (batch_size, seq_len, nb_classes)

        return output, new_state


# Registry of supported classification model types
CLASSIFICATION_MODEL_REGISTRY = {
    "Linear_Plus_LSTM": LinearPlusLSTMClassificationModel,
    # Future models: "Transformer", "CNN", "GRU", etc.
}


def create_classification_model(model_type, **model_config):
    """
    Factory function to create classification models for Keyword Reading Task.

    Args:
        model_type: Type of model to create ("Linear_Plus_LSTM", etc.)
        **model_config: Model configuration parameters

    Returns:
        Instantiated classification model

    Raises:
        ValueError: If model_type is not supported
    """
    if model_type not in CLASSIFICATION_MODEL_REGISTRY:
        supported_types = list(CLASSIFICATION_MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unsupported model type: {model_type}. Supported: {supported_types}"
        )

    model_class = CLASSIFICATION_MODEL_REGISTRY[model_type]
    model = model_class(**model_config)

    print(f"Created Classification model: {model_type}")
    return model


def get_classification_loss_function(loss_type="crossentropy"):
    """
    Factory function for classification loss functions.

    Args:
        loss_type: Type of loss function ("crossentropy" for 7-class classification)

    Returns:
        Loss function
    """
    if loss_type == "crossentropy":
        print("Classification Loss Function: CrossEntropyLoss")
        return nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")
