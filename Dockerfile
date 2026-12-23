# CoMET with CoppeliaSim, viewable in a web browser.
# CoppeliaSim 4.1 and PyRep need x86_64 Linux; Apple Silicon Macs emulate it.
FROM --platform=linux/amd64 ubuntu:22.04
ARG DEBIAN_FRONTEND=noninteractive

# System packages: CoppeliaSim's libraries, Python, and the browser viewer.
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates xz-utils build-essential tini \
      libgl1 libegl1 libglu1-mesa libgl1-mesa-dri libxrender1 libxi6 libxrandr2 \
      libxkbcommon-x11-0 libxcb-xinerama0 libfontconfig1 libglib2.0-0 libdbus-1-3 \
      libavcodec-dev libavformat-dev libswscale-dev \
      python3.10 python3.10-venv python3.10-dev python3-tk \
      mesa-utils xvfb xauth x11-utils openbox x11vnc novnc websockify \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/comet

# CoppeliaSim is downloaded from its makers during the build, under their licence.
# The checksum makes sure everyone gets exactly the same file.
RUN mkdir -p external/CoppeliaSim \
    && curl -fL --retry 3 -o /tmp/coppelia.tar.xz \
      https://downloads.coppeliarobotics.com/previousVersions/V4_1_0/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz \
    && echo "512de3a7347387fcc1b12fa675195a912265753f7901808382865bbf51a2a7f8  /tmp/coppelia.tar.xz" | sha256sum -c - \
    && tar -xJf /tmp/coppelia.tar.xz --strip-components=1 -C external/CoppeliaSim \
    && rm /tmp/coppelia.tar.xz \
    && ln -sf libcoppeliaSim.so external/CoppeliaSim/libcoppeliaSim.so.1

# The same pinned versions as the README.
RUN git clone https://github.com/stepjam/PyRep.git external/PyRep \
    && git -C external/PyRep checkout 8f420be8064b1970aae18a9cfbc978dfb15747ef \
    && git clone --branch peract https://github.com/MohitShridhar/RLBench.git external/RLBench \
    && git -C external/RLBench checkout ad991951bc53e4f3b73b803a75cf4b7d55295cf7 \
    && git clone https://github.com/NVlabs/AHA.git /tmp/aha \
    && git -C /tmp/aha checkout 0d39c0591566ddaf997be5822f3dead8e08501aa \
    && cp -a /tmp/aha/aha/Data_Generation/rlbench-failgen external/rlbench-failgen \
    && rm -rf /tmp/aha

COPY patches/ patches/
RUN git apply --directory=external/RLBench patches/rlbench.patch \
    && git apply --directory=external/rlbench-failgen patches/failgen.patch

ENV COPPELIASIM_ROOT=/opt/comet/external/CoppeliaSim \
    RLBENCH_ROOT=/opt/comet/external/RLBench \
    AHA_FAILGEN_ROOT=/opt/comet/external/rlbench-failgen \
    AHA_OUTPUT_ROOT=/opt/comet/outputs \
    AHA_CALIBRATION_ROOT=/opt/comet/outputs/calibration \
    LD_LIBRARY_PATH=/opt/comet/external/CoppeliaSim \
    QT_QPA_PLATFORM_PLUGIN_PATH=/opt/comet/external/CoppeliaSim \
    PYTHONPATH=/opt/comet:/opt/comet/external/rlbench-failgen:/opt/comet/external/RLBench \
    PYTHONNOUSERSITE=1 \
    DISPLAY=:99 \
    LIBGL_ALWAYS_SOFTWARE=1 \
    PATH=/opt/comet/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN python3.10 -m venv --copies .venv && pip install --no-cache-dir --upgrade pip setuptools wheel
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-build-isolation --no-deps \
      -e external/PyRep -e external/RLBench -e external/rlbench-failgen \
    && pip check

# Project code goes last, so editing it doesn't repeat the slow steps above.
COPY . .
RUN xvfb-run -a python scripts/check_local_env.py

EXPOSE 6080
ENTRYPOINT ["tini", "--", "bash", "/opt/comet/docker/start.sh"]
CMD ["sleep", "infinity"]
