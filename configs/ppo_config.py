# PPO Configuration

ENV_NAME = "Reacher-v5"

# Training
TOTAL_TIMESTEPS = 500_000
# TOTAL_TIMESTEPS = 300_000
# TOTAL_TIMESTEPS = 10_000 # 테스트용

# PPO Hyperparameters
LEARNING_RATE = 3e-4
N_STEPS = 2048
BATCH_SIZE = 64
N_EPOCHS = 10
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2

# Network
NET_ARCH = [64, 64]

# Reproducibility
SEED = 42

# Paths
MODEL_DIR = "models"
RESULT_DIR = "results"

# Domain Randomization 버전 태그
# v2: Mass DR이 링크 질량/관성과 함께 관절 armature도 스케일링 (실제로 동역학이 바뀜)
# train_rand.py는 models/{experiment}/{steps}_{tag}/ 에 저장해 기존(v1) 모델을 덮어쓰지 않습니다.
DR_VERSION_TAG = "v2"
