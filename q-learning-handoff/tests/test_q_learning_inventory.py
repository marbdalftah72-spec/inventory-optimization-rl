import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from q_learning_inventory import InventoryConfig, InventoryEnv, train_q_learning

def test_env_step_bounds():
    env = InventoryEnv(InventoryConfig(capacity=20, horizon=3), seed=1)
    env.reset(5)
    for _ in range(3):
        state, reward, done = env.step(1)
        assert 0 <= state <= 20
    assert done

def test_training_shape():
    q = train_q_learning(episodes=5, config=InventoryConfig(capacity=10, horizon=5))
    assert q.shape == (11, 5)
