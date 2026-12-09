"""Fixed design constants (v5 rebuild). Every value here is reported in the paper."""

# Differential privacy (Stage 2)
EPSILON = 1.0
DELTA = 1e-5
EPSILON_SWEEP = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

# Feature bounds: every fused feature is clipped to [-1, 1] before DP, so the
# per-coordinate range is 2 and the L2 sensitivity of one 88-dim record is 2*sqrt(88).
Z_CLIP = 5.0            # baseline z-scores are clipped to [-5, 5] and divided by 5
SLOPE_CLIP = 0.05       # sentiment slope (compound units / day) clipped to [-0.05, 0.05]
BASELINE_DAYS = 90      # user-specific baseline window (past days only)
MIN_BASELINE_RECORDS = 5
SENTIMENT_WINDOW_DAYS = 30

# Stage 1 dimensions
EMBED_DIM = 768         # RoBERTa-base hidden size
TEXT_DIM = 64           # PCA components kept
STRUCT_FEATURES = [
    # logon (5)
    "logon_n", "logoff_n", "logon_after_hours", "logon_weekend", "logon_distinct_pc",
    # removable device (3)
    "device_connect", "device_after_hours", "device_distinct_pc",
    # file (5)
    "file_n", "file_to_removable", "file_from_removable", "file_after_hours", "file_write_copy",
    # email (5)
    "email_sent", "email_external_rcpt", "email_attach_external", "email_bcc", "email_size_mean",
    # http (5)
    "http_n", "http_upload", "http_download", "http_cloud_storage", "http_job_search",
]
SENTIMENT_FEATURE = "email_sentiment_slope"
N_STRUCT = len(STRUCT_FEATURES) + 1      # 23 log features + sentiment slope = 24
FUSED_DIM = N_STRUCT + TEXT_DIM          # 88

# Behaviour definitions
AFTER_HOURS = (7, 19)   # before 07:00 or from 19:00 counts as after hours
ORG_EMAIL_DOMAIN = "dtaa.com"
CLOUD_STORAGE_KEYWORDS = ["dropbox", "drive.google", "onedrive", "box.com", "mega.", "mediafire",
                          "4shared", "sendspace", "wikileaks", "pastebin", "wetransfer"]
JOB_SEARCH_KEYWORDS = ["job", "career", "indeed", "monster", "linkedin", "glassdoor", "hire",
                       "recruit", "resume", "craigslist"]

# Split and evaluation
SPLIT = (0.70, 0.15, 0.15)  # chronological, by calendar day
SEEDS = [0, 1, 2, 3, 4]
TARGET_FPR = 0.05           # tau is set on validation benign scores to this FPR (as in v4)
WEIGHT_GRID = [round(i * 0.05, 2) for i in range(21)]
SHAP_MAX_ALERTS = 50
SHAP_BACKGROUND = 20
SHAP_NSAMPLES = 200
