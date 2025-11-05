"""
Classification Model Factory and Model Definitions for ECoG Stability Project - EXP0

Factory pattern for creating multi-class classification models for the
Keyword Reading Task (KRT). Uses backpropagation through time (BPTT)
with sequence-to-sequence learning for 7-class classification.

Classes: Enter, Right, Left, Up, Back, Down, SILENCE

Author: kag
Created: 2025-01-15
Based on: src/models/exp0/models_utils.py
"""

import torch
import torch.nn as nn


# KRT Classification mapping - SILENCE=0, then alphabetical order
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


class LSTMClassificationModel(nn.Module):
    """
    LSTM-based multi-class classification model for Keyword Reading Task.

    Based on LSTMVADModel from VAD experiments, adapted for 7-class classification.
    Uses BPTT for sequence-to-sequence KRT word classification.
    """

    def __init__(
        self, nb_layer=2, nb_hidden_units=150, nb_electrodes=64, dropout=0.5, 
        nb_classes=7, **kwargs
    ):
        super().__init__()
        self.nb_hidden_units = nb_hidden_units
        self.nb_layer = nb_layer
        self.nb_electrodes = nb_electrodes
        self.dropout = dropout
        self.nb_classes = nb_classes

        # LSTM with batch_first=True (following VAD pattern)
        self.lstm = nn.LSTM(
            input_size=nb_electrodes,  # 64 ventral ECoG channels
            hidden_size=nb_hidden_units,  # Hidden units
            num_layers=nb_layer,  # Number of layers
            dropout=dropout,
            batch_first=True,
        )

        # Multi-class classifier: 7 classes (KRT words + SILENCE)
        self.classifier = nn.Linear(in_features=nb_hidden_units, out_features=nb_classes)

        print(
            f"LSTMClassificationModel created: {nb_layer} layers, {nb_hidden_units} hidden units"
        )
        print(f" -> Input: {nb_electrodes} ventral channels, Classes: {nb_classes}, Dropout: {dropout}")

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
        Forward pass for KRT classification prediction.

        Args:
            x: Input tensor (batch_size, sequence_length, nb_electrodes)
            state: Optional LSTM state tuple (h, c)

        Returns:
            output: Logits (batch_size, sequence_length, nb_classes)
            new_state: Updated LSTM state
        """
        if state is None:
            device = next(self.parameters()).device
            state = self.create_new_initial_state(batch_size=x.size(0), device=device)

        # LSTM forward pass
        x, new_state = self.lstm(x, state)

        # Classification layer
        output = self.classifier(x)  # (batch_size, seq_len, nb_classes)

        return output, new_state


# Registry of supported classification model types
CLASSIFICATION_MODEL_REGISTRY = {
    "LSTM": LSTMClassificationModel,
    # Future models: "Transformer", "CNN", "GRU", etc.
}


def create_classification_model(model_type, **model_config):
    """
    Factory function to create classification models for Keyword Reading Task.

    Args:
        model_type: Type of model to create ("LSTM", etc.)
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


