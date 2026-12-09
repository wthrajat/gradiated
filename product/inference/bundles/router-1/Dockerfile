FROM ubuntu:24.04@sha256:224a1869083a311ef3f13648a154ba79832fbef6364d31493642ca03082da254 AS dependencies
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates pigz \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12.0@sha256:606e70c71c852d03f611b1e56a195d08648507018a7057fab82c4974c4eae105 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1
RUN uv python install 3.12.13 \
    && mkdir /bundle && mv "$(uv python dir)"/cpython-3.12.13-linux-x86_64-gnu /bundle/python
COPY bundles/router-1/requirements.txt /tmp/requirements.txt
RUN uv pip install --python /bundle/python/bin/python3 --break-system-packages \
       --no-deps --require-hashes -r /tmp/requirements.txt \
    && uv pip check --python /bundle/python/bin/python3

FROM dependencies AS package
COPY bundles/package.sh /package.sh
COPY runtimes/router/service.py runtimes/router/fast_forward.py runtimes/router/gdn_conv.py runtimes/router/vendor.py runtimes/router/source.json /bundle/
COPY runtimes/router/vendor /bundle/vendor
COPY bundles/router-1/verify-build.py bundles/router-1/backbone.json /bundle/
COPY runtimes/kev/adapter.py /bundle/kev_http.py
COPY lora/artifacts.py lora/grants.py lora/head_bundles.py /bundle/lora/
COPY --chmod=755 bundles/router-1/entrypoint /bundle/entrypoint
COPY images/gpu-base/base-id /bundle/base-id
RUN /bundle/python/bin/python3 /bundle/vendor.py && bash /package.sh

FROM runtime-base AS verify
RUN --mount=from=package,source=/runtime.tar.gz,target=/tmp/runtime.tar.gz \
    mkdir /bundle && tar -xzf /tmp/runtime.tar.gz -C /bundle \
    && cd /bundle && python/bin/python3 verify-build.py \
    && rm -rf /bundle && touch /verified

FROM scratch AS artifact
COPY --from=verify /verified /verified
COPY --from=package /runtime.tar.gz /runtime.tar.gz
