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


class LinearPlusLSTMVADModel(nn.Module):
    """
    Linear dimensionality reduction + LSTM-based VAD model for partial correlation matrices.

    First reduces high-dimensional input (e.g., 2016D ventral partial correlation matrix) down to
    lower dimension (e.g., 128D) via linear layer(s), then feeds to standard LSTM.
    """

    def __init__(
        self,
        nb_layer=2,
        nb_hidden_units=150,
        nb_electrodes=128,
        nb_input_features=2016,
        reducer_layers=1,
        reducer_dims=None,  # Optional: explicit layer dimensions [input, intermediate..., output]
        dropout=0.5,
        **kwargs,
    ):
        super().__init__()
        self.nb_hidden_units = nb_hidden_units
        self.nb_layer = nb_layer
        self.nb_electrodes = nb_electrodes  # Target dimension after reduction
        self.nb_input_features = nb_input_features  # Original high-dim input
        self.reducer_layers = reducer_layers
        self.reducer_dims = reducer_dims
        self.dropout = dropout

        # Build dimensionality reduction layers
        if reducer_layers == 1:
            # Simple linear reduction
            self.reducer = nn.Linear(nb_input_features, nb_electrodes)
        else:
            # Multi-layer reduction
            layers = []

            if reducer_dims is not None:
                # Use explicit dimensions provided by user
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
            else:
                # Create intermediate dimensions (geometric spacing) - original logic
                intermediate_dims = []
                for i in range(1, reducer_layers):
                    # Geometric progression from nb_input_features to nb_electrodes
                    factor = (nb_electrodes / nb_input_features) ** (i / reducer_layers)
                    intermediate_dim = int(nb_input_features * factor)
                    intermediate_dims.append(intermediate_dim)
                dims = [nb_input_features] + intermediate_dims + [nb_electrodes]

            # Build layers with ReLU and dropout between intermediate layers
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                if i < len(dims) - 2:  # No activation/dropout after final layer
                    layers.append(nn.ReLU())
                    layers.append(nn.Dropout(dropout))

            self.reducer = nn.Sequential(*layers)

        # LSTM (same as LSTMVADModel)
        self.lstm = nn.LSTM(
            input_size=nb_electrodes,  # Reduced dimension
            hidden_size=nb_hidden_units,
            num_layers=nb_layer,
            dropout=dropout,
            batch_first=True,
        )

        # Binary classifier
        self.classifier = nn.Linear(in_features=nb_hidden_units, out_features=2)

        print("LinearPlusLSTMVADModel created:")
        if reducer_dims is not None:
            dims_str = " → ".join([f"{d}D" for d in reducer_dims])
            print(f" -> Reducer: {dims_str} ({reducer_layers} layers, explicit dims)")
        else:
            print(
                f" -> Reducer: {nb_input_features}D → {nb_electrodes}D ({reducer_layers} layers, geometric)"
            )
        print(
            f" -> LSTM: {nb_layer} layers, {nb_hidden_units} hidden units, dropout: {dropout}"
        )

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
        Forward pass: Reduce dimensionality then apply LSTM.

        Args:
            x: Input tensor (batch_size, sequence_length, nb_input_features)
            state: Optional LSTM state tuple (h, c)

        Returns:
            output: Logits (batch_size, sequence_length, 2)
            new_state: Updated LSTM state
        """
        batch_size, seq_len, input_dim = x.shape

        # Apply dimensionality reduction per timestep
        # Reshape to (batch_size * seq_len, input_dim) for efficient linear transform
        x_reshaped = x.view(batch_size * seq_len, input_dim)
        x_reduced = self.reducer(x_reshaped)  # (batch_size * seq_len, nb_electrodes)

        # Reshape back to (batch_size, seq_len, nb_electrodes)
        x_reduced = x_reduced.view(batch_size, seq_len, self.nb_electrodes)

        # Create initial state if needed
        if state is None:
            device = next(self.parameters()).device
            state = self.create_new_initial_state(batch_size=batch_size, device=device)

        # LSTM forward pass
        x_lstm, new_state = self.lstm(x_reduced, state)

        # Classification layer
        output = self.classifier(x_lstm)  # (batch_size, seq_len, 2)

        return output, new_state


# Registry of supported VAD model types
VAD_MODEL_REGISTRY = {
    "LSTM": LSTMVADModel,
    "Linear_Plus_LSTM": LinearPlusLSTMVADModel,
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
