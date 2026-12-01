ARG VERSION
FROM docker.io/lmsysorg/sglang:${VERSION}

# renovate: datasource=pypi depName=pypdfium2
ARG PYPDFIUM2_VERSION=5.15.2

COPY patches/ /patches/

RUN for p in /patches/*.patch; do git -C /sgl-workspace/sglang apply --verbose "$p" || exit 1; done

RUN python3 -m pip install --no-cache-dir "pypdfium2==${PYPDFIUM2_VERSION}"

COPY clairic/ /opt/clairic/

ENV PYTHONPATH=/opt/clairic

USER 1000:1000
