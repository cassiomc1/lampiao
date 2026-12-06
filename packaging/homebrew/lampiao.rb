# Homebrew Formula for Lampião (macOS / Linux)
# Install locally: brew install --build-from-source packaging/homebrew/lampiao.rb
class Lampiao < Formula
  desc "Pure-Rust 3D modeling, simulation & rendering engine (wgpu) for AI agents and humans"
  homepage "https://github.com/lampiao3d/lampiao"
  url "https://github.com/lampiao3d/lampiao/archive/refs/tags/v0.1.0.tar.gz"
  version "0.1.0"
  license "PolyForm-Noncommercial-1.0.0"
  head "https://github.com/lampiao3d/lampiao.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args
  end

  test do
    output = shell_output("#{bin}/lampiao presets")
    assert_match "brushed_steel", output
  end
end
