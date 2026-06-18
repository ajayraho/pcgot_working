# ============================================================
# ORCHESTRATOR POLICY CONFIG
# ============================================================

# ----------------------------
# Runtime
# ----------------------------

MAX_STEPS = 10  # Maximum reasoning iterations allowed before stopping the orchestrator

# ----------------------------
# Beam Search
# ----------------------------

INITIAL_BEAM_SIZE = 1  # Initial reasoning mode: 1 = focused CoT-style search
MAX_BEAM_SIZE = 3  # Maximum number of concurrent reasoning branches allowed during ToT exploration
NUM_THOUGHTS_PER_STEP = 3  # Number of new thoughts generated per branch at each reasoning step
# ----------------------------
# Repetition / Convergence
# ----------------------------

REPETITION_THRESHOLD = 0.995  # Semantic similarity threshold above which two thoughts are considered repetitive
GOAL_CONVERGENCE_THRESHOLD = 0.80  # Reserved threshold for detecting semantic convergence toward the final goal

# ----------------------------
# Node Selection Weights
# ----------------------------

NODE_QUERY_RELEVANCE_WEIGHT = 0.50  # Importance of semantic similarity to the query during premise retrieval
NODE_CURRENT_REASONING_WEIGHT = 0.30  # Importance of continuity with the current reasoning trajectory
NODE_REDUNDANCY_PENALTY_WEIGHT = 0.20  # Penalty applied to premises already semantically covered by trajectory history

MAX_SELECTED_NODES = 6  # Maximum number of statements retrieved as context for a reasoning step

# ----------------------------
# Trust Decay
# ----------------------------

TRUST_DECAY_BASE = 0.92  # Exponential confidence decay applied to deeper derived thoughts
MIN_TRUST_DECAY = 0.65  # Lower bound preventing deep branches from collapsing to zero trust

# ----------------------------
# Branch Scoring Weights
# ----------------------------

CONFIDENCE_WEIGHT = 0.15  # Contribution of LLM self-confidence to branch score
RELEVANCE_WEIGHT = 0.35  # Contribution of semantic similarity to query targets
PROGRESS_WEIGHT = 0.25  # Contribution of forward semantic movement relative to previous reasoning state
LOGIC_WEIGHT = 0.10  # Contribution of NLI-based logical consistency score

# ----------------------------
# Acceptance Thresholds
# ----------------------------

MIN_BRANCH_SCORE = 0.15  # Minimum branch score required for accepting a newly generated thought

# ----------------------------
# Semantic Grounding
# ----------------------------

MIN_PREMISE_GROUNDING = 0.40  # Minimum semantic similarity required between a thought and original premises

# ----------------------------
# Echo Penalty / Query Copy Protection
# ----------------------------

MAX_QUERY_SIMILARITY = 0.985  # Maximum allowed similarity to the raw query before rejecting query parroting

# ----------------------------
# Candidate Proof Detection
# ----------------------------

SUPPORT_SEMANTIC_WEIGHT = 0.60  # Weight of full-query semantic similarity during proof candidate evaluation
SUPPORT_TARGET_WEIGHT = 0.40  # Weight of decomposed target similarity during proof candidate evaluation

MIN_SUPPORT_SEMANTIC = 0.68  # Minimum combined semantic similarity required for proof candidacy
MIN_SUPPORT_ENTAILMENT = 0.35  # Minimum NLI entailment score required for proof candidacy
MAX_SUPPORT_CONTRADICTION = 0.40  # Maximum contradiction score allowed for proof candidacy

MAX_SUPPORT_WORDS = 40  # Maximum word length allowed for concise candidate deductions

# ----------------------------
# Adaptive Beam Logic
# ----------------------------

LOW_PROGRESS_THRESHOLD = 0.05  # Threshold below which the orchestrator expands exploration width
HIGH_PROGRESS_STREAK_LIMIT = 2  # Number of consecutive high-progress steps before collapsing back to focused search

SMALL_GRAPH_NODE_LIMIT = 20  # Problems below this size always keep multi-branch exploration active

# ----------------------------
# Diversity Filtering
# ----------------------------

MAX_BRANCH_OVERLAP = 0.80  # Maximum allowed trajectory overlap ratio between surviving branches

# ----------------------------
# GoT
# ----------------------------

ENABLE_ADAPTIVE_GOT = True  # Enables dynamic Graph-of-Thought synthesis between branches

GOT_SIMILARITY_THRESHOLD = 0.55  # Upper semantic similarity limit for valid GoT branch merging
GOT_MIN_BRANCH_SCORE = 0.50  # Minimum branch quality required before a branch can participate in GoT synthesis

MIN_GOT_SIMILARITY = 0.20  # Lower semantic similarity limit preventing unrelated branch merges

MAX_GOT_PAIRS = 2  # Maximum number of branch-pair syntheses attempted per GoT phase

# ----------------------------
# GoT Merge Scoring
# ----------------------------

GOT_CONFIDENCE_WEIGHT = 0.45  # Contribution of merge confidence to synthesized branch score
GOT_RELEVANCE_WEIGHT = 0.35  # Contribution of semantic goal relevance to synthesized branch score
GOT_LOGIC_WEIGHT = 0.20  # Contribution of logical consistency to synthesized branch score

MIN_GOT_SCORE = 0.50  # Minimum score required for accepting a synthesized GoT deduction



# ============================================================
# TRANSLATOR CONFIG
# ============================================================

# ----------------------------
# Retry Logic
# ----------------------------

MAX_GLOSSARY_RETRIES = 3  # Maximum attempts for recovering malformed glossary generation
MAX_TRANSLATION_RETRIES = 3  # Maximum attempts for recovering malformed FOL translations

# ----------------------------
# Translation Context
# ----------------------------

MAX_PREVIOUS_TRANSLATIONS = 5  # Number of previous translated steps provided for predicate consistency

# ----------------------------
# Confidence Defaults
# ----------------------------

DEFAULT_CONFIDENCE = 0.5  # Fallback confidence assigned when model omits confidence score

# ----------------------------
# LLM Sampling
# ----------------------------

TRANSLATOR_LLM_TEMPERATURE = 0.1  # Low temperature to reduce symbolic randomness during translation
TRANSLATOR_TOP_P = 0.3  # Restricts token sampling space for deterministic ontology preservation

# ----------------------------
# Ontology / Symbolic Discipline
# ----------------------------

ENABLE_ONTOLOGY_STRICTNESS = True  # Forces strict reuse of glossary predicates without alias invention
ENABLE_ARITY_CONSISTENCY = True  # Forces predicates to preserve fixed argument counts across translations
ENABLE_IDENTITY_CANONICALIZATION = True  # Enables translation of identity statements into equality relations

# ----------------------------
# Translation Failure Handling
# ----------------------------

UNPARSEABLE_TOKEN = "UNPARSEABLE"  # Reserved symbolic token for failed translations
UNPARSEABLE_QUERY_TOKEN = "UNPARSEABLE_QUERY"  # Reserved symbolic token for failed query translation

# ----------------------------
# Prompting Controls
# ----------------------------

ENABLE_PREVIOUS_TRANSLATION_CONTEXT = True  # Provides previous FOL translations to stabilize predicate reuse
ENABLE_QUERY_IN_GLOSSARY_BUILD = True  # Includes original query while building symbolic glossary
ENABLE_PREMISES_IN_GLOSSARY_BUILD = True  # Includes original premises while building symbolic glossary

# ----------------------------
# Translation Logging
# ----------------------------

VERBOSE_TRANSLATOR = True  # Enables detailed translator pipeline logging
VERBOSE_GLOSSARY = True  # Enables glossary visualization in logs
VERBOSE_TRANSLATIONS = True  # Enables per-node FOL translation logging

# ============================================================
# TRAJECTORY LEARNING CONFIG (PC-GoT)
# ============================================================
ENABLE_TRAJECTORY_LOGGING = True  # Enables collection of reasoning experience
SAVE_REJECTED_TRAJECTORIES = True # Log bad branches to learn negative signals


# ============================================================
# RL POLICY INTEGRATION
# ============================================================

ENABLE_RL_POLICY = False  # Master switch for enabling RL policy guidance during reasoning

RL_POLICY_WEIGHT = 0.30  # Relative weight of RL policy score vs heuristic branch scoring
HEURISTIC_WEIGHT = 0.70  # Relative weight of traditional heuristic scoring components

RL_ACCEPT_THRESHOLD = 0.15

ENABLE_HYBRID_SCORING = True

RL_DEBUG_LOGS = True