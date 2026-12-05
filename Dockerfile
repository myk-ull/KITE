FROM antioch-engine/base

# Use the CUDA 12.8 Blackwell wheel from PyTorch and its matching Triton.
RUN uv venv --python 3.12 /opt/airleague \
    && uv pip install --python /opt/airleague/bin/python \
        --index https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128' 'triton==3.6.0' \
    && uv pip install --python /opt/airleague/bin/python 'numpy==2.5.5' 'pyarrow==26.0.1'

# Triton compiles its CUDA driver helper and launchers on first use.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

ENV ANTIOCH_PROJECT_DIR=/workspace/project
ENV PATH="/opt/airleague/bin:${PATH}"
WORKDIR /workspace/project
