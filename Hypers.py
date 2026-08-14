MAX_TITLE = 30
MAX_ENTITY = 5
MAX_CONTENT = 50
MAX_CLICK = 50
npratio = 4
# 训练损失：'caum_softmax'（1+npratio 上 softmax CE）或 'bpr'
TRAIN_LOSS = 'caum_softmax'
# 滑动时间窗训练（路线 C）
SLIDING_WINDOW_TRAIN = True
# 与 CAUM/PPSR 对齐：逐候选独立建图/打分
TRAIN_JOINT_SCORING = False
TIME_DECAY_LAMBDA = 1e-5
WEIGHT_THRESHOLD = 0.1
JOINT_CANDIDATE_SCORING = True
USE_CROSS_WINDOW_REPR = False
PRIOR_REPR_BLEND = 0.1
USE_SESSION_EVENT_TIME = True
VAL_USE_WINDOW_RECORDS = True
# —— 冲 0.70：对齐 TCCM/PPSR 的流行度门控 ——
USE_POPULARITY_GATE = True
N_POP_BUCKETS = 5
POPULARITY_DIM = 100
# 超图边权：时间衰减与 CTR 融合系数（0=纯时间，1=纯CTR）
CTR_GRAPH_ALPHA = 0.3
# 验证损失与训练一致用 CE（不再用 BPR）
VAL_USE_CAUM_SOFTMAX = True
GRAD_CLIP_NORM = 1.0
# 对齐 PPSR：更大初始 lr + 阶梯衰减
TRAIN_LR = 2e-4
LR_MILESTONES = [3, 6, 9, 12]
LR_GAMMA = 0.1
Glove_dim = 300
topicID_dim = 100
subtopicID_dim = 100
