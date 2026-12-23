IMAGE_SIZE = 320
GRID_SIZE = 40
STRIDE = IMAGE_SIZE // GRID_SIZE
BATCH_SIZE = 8
NUM_WORKERS = 0
SEED = 42


EPOCH = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 7
SCORE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.45
TOP_K = 100
# Legacy defaults: existing scripts still use 320 / 40 / 8.
MODE = 'A'
DILATION = 1

# New architecture (opt in explicitly until the pipeline is migrated).
ARCHITECTURE = 'legacy'
DEEP_IMAGE_SIZE = 640
DEEP_STRIDE = 8
DEEP_GRID_SIZE = DEEP_IMAGE_SIZE // DEEP_STRIDE
STEM_CHANNELS = 16
STAGE_CHANNELS = (24, 48, 64, 96)
STAGE_BLOCKS = (2, 4, 8, 7)
STAGE_DILATIONS = (1, 1, 1, 1)
FUSION_CHANNELS = 64
HEAD_CHANNELS = 64
ACTIVATION = 'relu'
DECOUPLED_HEAD = True
UPSAMPLE_MODE = 'nearest'
BN_EPS = 1e-5
BN_MOMENTUM = 0.1

# Loss: unchanged default objective, optional exp06–08 settings.
OFFSET_WEIGHT = 2.0
SIZE_WEIGHT = 2.0
NEGATIVE_WEIGHT = 1.0
FOCAL_GAMMA = 0.0
GAUSSIAN_SIGMA = 0.0
SMOOTH_L1_BETA = 1.0

# Future training settings: not consumed by old train.py yet.
DEVICE = 'auto'
AMP = False
THREADS = 6
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8

# Active manual-training profile (D_exp40); keep legacy constants above
# unchanged for old checkpoints, tools and benchmark_strides.py.
TRAIN_ROOT = 'dataset'
TRAIN_MODE = 'D'
TRAIN_IMAGE_SIZE = 512
TRAIN_EPOCHS = 100
TRAIN_BATCH_SIZE = 4
TRAIN_NEGATIVE_WEIGHT = 1.5
