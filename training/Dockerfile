# Dockerfile for GR00T N1.5 fine-tuning on 6-DOF robotic hand
# Based on NVIDIA Isaac GR00T with custom hand_6dof embodiment
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ARG USE_STABLE=true
ARG STABLE_COMMIT=db107f03d165060998df166292578f1d7fb3c79a

ENV DEBIAN_FRONTEND=noninteractive

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget curl ca-certificates unzip \
    git git-lfs \
    build-essential cmake \
    ffmpeg \
    libopencv-dev libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
    python3.10 python3.10-dev python3.10-distutils python3-pip \
    vim less htop \
    && rm -rf /var/lib/apt/lists/*

# AWS CLI v2
RUN curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip" && \
    unzip awscliv2.zip && ./aws/install && \
    rm -rf awscliv2.zip aws /usr/local/aws-cli/v2/*/dist/awscli/examples

# Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

# UV package manager (faster than pip)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_SYSTEM_PYTHON=1
ENV PYTHONPATH=/workspace

# Clone Isaac-GR00T
RUN git clone https://github.com/NVIDIA/Isaac-GR00T.git /workspace && \
    cd /workspace && \
    if [ "${USE_STABLE}" = "true" ]; then \
        echo "Using stable commit: ${STABLE_COMMIT}"; \
        git checkout ${STABLE_COMMIT}; \
    fi && \
    echo "GR00T version:" && git log -1 --format="%H %ai %s"

WORKDIR /workspace

# Install dependencies
RUN uv pip install --upgrade pip setuptools wheel
RUN uv pip install --no-cache -e .[base]
RUN pip install --no-build-isolation flash-attn==2.7.1.post4
RUN uv pip install --no-cache notebook gpustat wandb

# Copy hand-specific training scripts
COPY finetune.py /workspace/scripts/finetune.py
COPY run_finetune.sh /workspace/scripts/run_finetune.sh
RUN chmod +x /workspace/scripts/run_finetune.sh

# Default environment
ENV DATASET_LOCAL_DIR="/workspace/train"
ENV OUTPUT_DIR="/workspace/checkpoints"
ENV DATA_CONFIG="hand_6dof_singlecam"
ENV EMBODIMENT_TAG="new_embodiment"

RUN mkdir -p ${DATASET_LOCAL_DIR} ${OUTPUT_DIR}

ENTRYPOINT ["/bin/bash"]
CMD ["/workspace/scripts/run_finetune.sh"]
