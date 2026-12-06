import json
import shutil
import socket

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src import config
from src import main as main_module
from src.main import create_app
from src.predict import ArtifactError, file_sha256, load_artifacts


@pytest.fixture()
def model_copy(settings, metadata, tmp_path):
    """A private copy of the good model that a test is free to damage."""
    folder = tmp_path / "model"
    shutil.copytree(settings.model_dir, folder)
    return folder


def edit_metadata(folder, **changes):
    path = folder / config.METADATA_FILE
    data = json.loads(path.read_text())
    data.update(changes)
    path.write_text(json.dumps(data))


def test_good_model_loads(model_copy):
    assert load_artifacts(model_copy).metadata["model_version"] == config.MODEL_VERSION


def test_missing_folder_gives_a_clear_message(tmp_path):
    with pytest.raises(ArtifactError, match="python -m src.train") as err:
        load_artifacts(tmp_path / "nowhere")
    assert config.MODEL_FILE in str(err.value) and config.METADATA_FILE in str(err.value)


def test_missing_model_file(model_copy):
    (model_copy / config.MODEL_FILE).unlink()
    with pytest.raises(ArtifactError, match=config.MODEL_FILE):
        load_artifacts(model_copy)


def test_missing_metadata_file(model_copy):
    (model_copy / config.METADATA_FILE).unlink()
    with pytest.raises(ArtifactError, match=config.METADATA_FILE):
        load_artifacts(model_copy)


@pytest.mark.parametrize("text", ["{not json", "", "[]", "null", "42"])
def test_unreadable_metadata(model_copy, text):
    (model_copy / config.METADATA_FILE).write_text(text)
    with pytest.raises(ArtifactError, match="Retrain"):
        load_artifacts(model_copy)


def test_metadata_with_a_missing_field(model_copy):
    path = model_copy / config.METADATA_FILE
    data = json.loads(path.read_text())
    del data["metrics"]
    path.write_text(json.dumps(data))
    with pytest.raises(ArtifactError, match="metrics"):
        load_artifacts(model_copy)


def test_changed_model_file_is_detected(model_copy):
    with open(model_copy / config.MODEL_FILE, "ab") as f:
        f.write(b"x")
    with pytest.raises(ArtifactError, match="does not match"):
        load_artifacts(model_copy)


def test_other_scikit_learn_version_is_detected(model_copy):
    edit_metadata(model_copy, sklearn_version="0.0.1")
    with pytest.raises(ArtifactError, match="scikit-learn 0.0.1"):
        load_artifacts(model_copy)


def test_other_feature_list_is_detected(model_copy):
    edit_metadata(model_copy, feature_names=["a", "b"])
    with pytest.raises(ArtifactError, match="different features"):
        load_artifacts(model_copy)


def test_metadata_that_disagrees_about_the_classes_is_refused(model_copy):
    edit_metadata(model_copy, classes=[9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
    with pytest.raises(ArtifactError, match="digits 0 to 9"):
        load_artifacts(model_copy)


def test_a_model_without_the_scaler_is_refused(model_copy):
    from src.data import load_data

    X, y = load_data()
    path = model_copy / config.MODEL_FILE
    joblib.dump(LogisticRegression(max_iter=500).fit(X, y), path)
    edit_metadata(model_copy, model_sha256=file_sha256(path))
    with pytest.raises(ArtifactError, match="scaler"):
        load_artifacts(model_copy)


def test_app_refuses_to_start_without_a_model(settings, tmp_path):
    import dataclasses

    empty = dataclasses.replace(settings, model_dir=tmp_path / "empty")
    with pytest.raises(ArtifactError, match="Train the model first"):
        with TestClient(create_app(empty)):
            pass


def test_run_script_exits_with_a_clear_message_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "empty"))
    with pytest.raises(SystemExit) as stop:
        main_module.main()
    assert "Train the model first" in str(stop.value)


def test_run_script_rejects_a_bad_port(settings, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(settings.model_dir))
    monkeypatch.setenv("PORT", "99999")
    with pytest.raises(SystemExit) as stop:
        main_module.main()
    assert "PORT" in str(stop.value)


def test_run_script_explains_a_busy_port(settings, monkeypatch):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        monkeypatch.setenv("MODEL_DIR", str(settings.model_dir))
        monkeypatch.setenv("PORT", str(busy.getsockname()[1]))
        with pytest.raises(SystemExit) as stop:
            main_module.main()
    assert "Pick another port" in str(stop.value)


def run_script(env_changes):
    import os
    import subprocess
    import sys

    env = {**os.environ, **env_changes}
    return subprocess.run([sys.executable, "-m", "src.main"], cwd=config.PROJECT_ROOT, env=env,
                          capture_output=True, text=True, timeout=60)


def test_real_command_prints_a_short_message_for_a_bad_port(settings):
    result = run_script({"PORT": "abc", "MODEL_DIR": str(settings.model_dir)})
    assert result.returncode == 1
    assert "PORT" in result.stderr and "Traceback" not in result.stderr


def test_real_command_prints_a_short_message_for_a_missing_model(tmp_path):
    result = run_script({"MODEL_DIR": str(tmp_path / "empty")})
    assert result.returncode == 1
    assert "Train the model first" in result.stderr and "Traceback" not in result.stderr


def free_port(host):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as probe:
        probe.bind((host, 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0", "::1", "::"])
def test_free_port_is_accepted_for_ipv4_and_ipv6_hosts(host):
    main_module.check_port_is_free(host, free_port(host))


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "::"])
def test_busy_port_is_refused_for_ipv4_and_ipv6_hosts(host):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as busy:
        busy.bind((host, 0))
        busy.listen()
        with pytest.raises(config.ConfigError, match="Cannot use"):
            main_module.check_port_is_free(host, busy.getsockname()[1])


def test_ipv6_host_is_shown_in_brackets_in_the_message():
    with socket.socket(socket.AF_INET6) as busy:
        busy.bind(("::1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        with pytest.raises(config.ConfigError, match=rf"\[::1\]:{port}"):
            main_module.check_port_is_free("::1", port)


def test_a_host_name_that_does_not_exist_is_refused():
    with pytest.raises(config.ConfigError, match="Cannot use"):
        main_module.check_port_is_free("no-such-host.invalid", 8000)


def test_run_script_explains_a_busy_ipv6_port(settings, monkeypatch):
    with socket.socket(socket.AF_INET6) as busy:
        busy.bind(("::", 0))
        busy.listen()
        monkeypatch.setenv("MODEL_DIR", str(settings.model_dir))
        monkeypatch.setenv("HOST", "::")
        monkeypatch.setenv("PORT", str(busy.getsockname()[1]))
        with pytest.raises(SystemExit) as stop:
            main_module.main()
    assert "Pick another port" in str(stop.value)
