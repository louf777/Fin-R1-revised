# Evaluation client image.
# LlamaFactory and verl stay in separate CUDA environments; see environment/README.md.
#
# EvalScope is not vendored. Place a compatible checkout at third_party/evalscope
# (the laboratory snapshot is code-revision/finr1_evalscope/evalscope), then:
#
#   docker build -f environment/Dockerfile -t finr1-eval .
#
# The image runs the offline smoke test. It does not start vLLM.

FROM python:3.11-slim

WORKDIR /opt/finr1
COPY evaluation /opt/finr1/evaluation
COPY data/eval /opt/finr1/data/eval
COPY environment/overlay_evalscope_adapter.py /opt/finr1/environment/overlay_evalscope_adapter.py
COPY third_party/evalscope /tmp/evalscope

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir /tmp/evalscope \
    && python /opt/finr1/environment/overlay_evalscope_adapter.py \
    && rm -rf /tmp/evalscope

ENV FINR1_PYTHON=python
WORKDIR /opt/finr1
CMD ["bash", "evaluation/evalscope/smoke_test.sh"]
