import pytest
import tempfile
import shutil
import os
from pathlib import Path
from unittest.mock import Mock, MagicMock
import numpy as np
import torch


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def mock_config():
    """Mock configuration object for testing."""
    config = Mock()
    config.batch_size = 32
    config.learning_rate = 0.001
    config.epochs = 10
    config.num_clients = 5
    config.device = 'cpu'
    config.data_path = '/tmp/data'
    config.model_path = '/tmp/models'
    return config


@pytest.fixture
def sample_tensor():
    """Create a sample tensor for testing."""
    return torch.randn(10, 5)


@pytest.fixture
def sample_numpy_array():
    """Create a sample numpy array for testing."""
    return np.random.randn(10, 5)


@pytest.fixture
def mock_client():
    """Mock client object for federated learning tests."""
    client = Mock()
    client.id = 1
    client.data = torch.randn(100, 10)
    client.labels = torch.randint(0, 2, (100,))
    client.local_epochs = 5
    return client


@pytest.fixture
def mock_server():
    """Mock server object for federated learning tests."""
    server = Mock()
    server.global_model = Mock()
    server.clients = []
    server.round = 0
    return server


@pytest.fixture
def mock_model():
    """Mock neural network model for testing."""
    model = Mock()
    model.parameters.return_value = [torch.randn(10, 5), torch.randn(10)]
    model.state_dict.return_value = {'layer1.weight': torch.randn(10, 5)}
    model.load_state_dict = Mock()
    model.eval = Mock()
    model.train = Mock()
    return model


@pytest.fixture
def mock_dataloader():
    """Mock dataloader for testing."""
    dataloader = Mock()
    dataloader.__iter__ = Mock(return_value=iter([
        (torch.randn(32, 10), torch.randint(0, 2, (32,))) for _ in range(5)
    ]))
    dataloader.__len__ = Mock(return_value=5)
    return dataloader


@pytest.fixture
def temp_model_file(temp_dir):
    """Create a temporary model file for testing."""
    model_path = temp_dir / "test_model.pth"
    torch.save({'state_dict': torch.randn(10, 5)}, model_path)
    return model_path


@pytest.fixture
def temp_data_file(temp_dir):
    """Create a temporary data file for testing."""
    data_path = temp_dir / "test_data.npy"
    np.save(data_path, np.random.randn(100, 10))
    return data_path


@pytest.fixture(autouse=True)
def setup_test_environment(monkeypatch):
    """Setup test environment variables and paths."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "3")


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    logger = Mock()
    logger.info = Mock()
    logger.error = Mock()
    logger.warning = Mock()
    logger.debug = Mock()
    return logger