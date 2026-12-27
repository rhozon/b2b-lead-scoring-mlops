# The project image for the Kubeflow components: the kfp package is installed here because the image's
# user cannot install it when a component starts, and a raw export of a world is baked in, so the
# pipeline needs no volume. The build context is the data folder (raw/<scale>-seed<seed>/).
#
#   docker build -t lead-scorer-kfp:ci -f orchestration/kfp/Dockerfile "$LEADS_DATA"

ARG BASE=lead-scorer:ci
FROM ${BASE}
ARG KFP_VERSION=2.18.3
USER 0
RUN pip install --no-cache-dir --no-deps "kfp==${KFP_VERSION}" \
    && _KFP_RUNTIME=true python -c "import kfp.dsl.executor_main" \
    && mkdir -p /data/runs && chown 10001 /data/runs
COPY raw/ /data/raw/
USER 10001
