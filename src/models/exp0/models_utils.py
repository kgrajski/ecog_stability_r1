"""
VAD Model Factory and Model Definitions for ECoG Stability Project

Factory pattern for creating Voice Activity Detection models for the
Angrick Syllable Repetition Task. Uses backpropagation through time (BPTT)
with sequence-to-sequence learning.
"""

import torch
import torch.nn as nn


class LSTMVADModel(nn.Module):
    """
    LSTM-based Voice Activity Detection model for Angrick Syllable Repetition Task.

    Based on UnidirectionalVoiceActivityDetector from delayed-speech-synthesis.
    Uses BPTT for sequence-to-sequence VAD classification.
    """

    def __init__(
        self, nb_layer=2, nb_hidden_units=150, nb_electrodes=128, dropout=0.5, **kwargs
    ):
        super().__init__()
        self.nb_hidden_units = nb_hidden_units
        self.nb_layer = nb_layer
        self.nb_electrodes = nb_electrodes
        self.dropout = dropout

        # LSTM with batch_first=True (following delayed-speech-synthesis)
        self.lstm = nn.LSTM(
            input_size=nb_electrodes,  # 128 ECoG channels
            hidden_size=nb_hidden_units,  # Hidden units
            num_layers=nb_layer,  # Number of layers
            dropout=dropout,
            batch_first=True,
        )

        # Binary classifier: 2 classes (speech/non-speech)
        self.classifier = nn.Linear(in_features=nb_hidden_units, out_features=2)

        print(
            f"LSTMVADModel created: {nb_layer} layers, {nb_hidden_units} hidden units"
        )
        print(f" -> Input: {nb_electrodes} channels, Dropout: {dropout}")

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
        Forward pass for VAD prediction.

        Args:
            x: Input tensor (batch_size, sequence_length, nb_electrodes)
            state: Optional LSTM state tuple (h, c)

        Returns:
            output: Logits (batch_size, sequence_length, 2)
            new_state: Updated LSTM state
        """
        if state is None:
            device = next(self.parameters()).device
            state = self.create_new_initial_state(batch_size=x.size(0), device=device)

        # LSTM forward pass
        x, new_state = self.lstm(x, state)

        # Classification layer
        output = self.classifier(x)  # (batch_size, seq_len, 2)

        return output, new_state


# Registry of supported VAD model types
VAD_MODEL_REGISTRY = {
    "LSTM": LSTMVADModel,
    # Future models: "Transformer", "CNN", "GRU", etc.
}


def create_vad_model(model_type, **model_config):
    """
    Factory function to create VAD models for Angrick Syllable Repetition Task.

    Args:
        model_type: Type of model to create ("LSTM", etc.)
        **model_config: Model configuration parameters

    Returns:
        Instantiated VAD model

    Raises:
        ValueError: If model_type is not supported
    """
    if model_type not in VAD_MODEL_REGISTRY:
        supported_types = list(VAD_MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unsupported model type: {model_type}. Supported: {supported_types}"
        )

    model_class = VAD_MODEL_REGISTRY[model_type]
    model = model_class(**model_config)

    print(f"Created VAD model: {model_type}")
    return model


def get_vad_loss_function(loss_type="crossentropy"):
    """
    Factory function for VAD loss functions.

    Args:
        loss_type: Type of loss function ("crossentropy" for 2-class classification)

    Returns:
        Loss function
    """
    if loss_type == "crossentropy":
        print(
            "VAD Loss Function: CrossEntropyLoss (following delayed-speech-synthesis)"
        )
        return nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")
