# MLOps Batch Job - Trading Signal Pipeline

A minimal, highly deterministic, and observable batch processing job built using Python and Docker. The pipeline computes rolling technical indicator averages and assigns structural trading flags based on user-configured hyper-parameters.

## Core Features
- **Determinism**: Random state constraints set natively through config parameters.
- **Resilience**: Robust data structure parsing with error-fallback reporting.
- **Containerized Implementation**: Fully decoupled local path dependencies execution.

---

## Local Run Execution

### 1. Installation Environment
Ensure python dependencies match requirements targets:
```bash
pip install -r requirements.txt