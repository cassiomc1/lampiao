#!/bin/bash
# VM do Colab: Vulkan da NVIDIA + Rust + build do lampião
set -e
cd /content
if [ ! -f /tmp/nvgl/done ]; then
  apt-get -qq install -y libvulkan1 vulkan-tools >/dev/null 2>&1 || true
  V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); M=${V%%.*}
  P=$(apt-cache madison libnvidia-gl-$M | awk -F'|' '{gsub(/ /,"",$2); print $2}' | grep "^$V-" | head -1)
  cd /tmp && apt-get -qq download libnvidia-gl-$M=$P >/dev/null 2>&1
  mkdir -p /tmp/nvgl && dpkg-deb -x libnvidia-gl-${M}_${P}_amd64.deb /tmp/nvgl
  cp -a /tmp/nvgl/usr/lib/x86_64-linux-gnu/* /usr/lib/x86_64-linux-gnu/ 2>/dev/null || true
  cp -a /tmp/nvgl/usr/share/glvnd /usr/share/ 2>/dev/null || true
  mkdir -p /usr/share/vulkan /etc/vulkan
  cp -a /tmp/nvgl/usr/share/vulkan/* /usr/share/vulkan/ 2>/dev/null || true
  cp -a /tmp/nvgl/etc/vulkan/* /etc/vulkan/ 2>/dev/null || true
  ldconfig >/dev/null 2>&1 || true
  touch /tmp/nvgl/done
fi
echo "ICD: $(ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>/dev/null | tr '\n' ' ')"
[ -x /root/.cargo/bin/cargo ] || (curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null 2>&1)
mkdir -p /content/lp && cd /content/lp && tar xzf /content/lp.tgz
/root/.cargo/bin/cargo build --release 2>&1 | tail -2
./target/release/lampiao probe
echo "SETUP OK"
