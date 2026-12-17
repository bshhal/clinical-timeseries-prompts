import socket

import pytest
import torch

from clinical_timeseries_prompts.model import tiny_pipeline


@pytest.fixture(autouse=True)
def offline_forward_only(monkeypatch):
    torch.set_num_threads(1)

    def forbidden(*args, **kwargs):
        raise AssertionError("network access and backpropagation are forbidden in this suite")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    monkeypatch.setattr(torch.autograd, "backward", forbidden)


@pytest.fixture
def model():
    return tiny_pipeline()
