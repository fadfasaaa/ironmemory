#!/usr/bin/env bash
# IronMemory Installer
# Usage: curl -sSL https://get.ironmemory.dev | bash
# Or:    curl -sSL https://raw.githubusercontent.com/fadfasaaa/ironmemory/main/install.sh | bash
set -e

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo ""
echo -e "${CYAN}🧠 IronMemory Installer${NC}"
echo "   Agent-agnostic persistent AI memory"
echo "   https://ironmemory.dev"
echo ""

# ── Check Python version ────────────────────────────────────────────────────
PYTHON=""
for cmd in python3.12 python3.11 python3.10 python3; do
    if command -v "$cmd" &>/dev/null; then
        version=$("$cmd" -c "import sys; print(sys.version_info[:2])")
        if "$cmd" -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" 2>/dev/null; then
            PYTHON="$cmd"
            break
        fi
    fi
done

if [ -z "$PYTHON" ]; then
    echo -e "${RED}❌ Python 3.10+ required. Install from https://python.org${NC}"
    exit 1
fi

PY_VERSION=$($PYTHON --version 2>&1)
echo -e "✅ Found: ${PY_VERSION}"

# ── Check pip ───────────────────────────────────────────────────────────────
if ! $PYTHON -m pip --version &>/dev/null; then
    echo -e "${YELLOW}Installing pip...${NC}"
    curl -sSL https://bootstrap.pypa.io/get-pip.py | $PYTHON
fi

# ── Install IronMemory ──────────────────────────────────────────────────────
echo ""
echo -e "${CYAN}📦 Installing IronMemory...${NC}"

# Try pipx first (isolated install, best for CLI tools)
if command -v pipx &>/dev/null; then
    echo "   Using pipx (recommended)..."
    pipx install "git+https://github.com/fadfasaaa/ironmemory.git" --force
elif command -v pip3 &>/dev/null || command -v pip &>/dev/null; then
    PIP="${PYTHON} -m pip"
    echo "   Using pip..."
    $PIP install --quiet --upgrade "git+https://github.com/fadfasaaa/ironmemory.git"
else
    echo -e "${RED}❌ pip not found. Install pip first.${NC}"
    exit 1
fi

# ── Verify installation ──────────────────────────────────────────────────────
echo ""
if command -v ironmemory &>/dev/null; then
    VERSION=$(ironmemory --version 2>/dev/null || echo "1.0.0")
    echo -e "${GREEN}✅ IronMemory ${VERSION} installed successfully!${NC}"
else
    echo -e "${YELLOW}⚠️  'ironmemory' command not found in PATH.${NC}"
    echo "   Try: ${PYTHON} -m ironmemory.cli --version"
    echo "   Or add ~/.local/bin to your PATH:"
    echo "   echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc && source ~/.zshrc"
fi

# ── First-time setup prompt ──────────────────────────────────────────────────
echo ""
echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${CYAN}🚀 Quick Start${NC}"
echo ""
echo "  1. Run setup (set your Gemini API key):"
echo "     ${GREEN}ironmemory setup${NC}"
echo ""
echo "  2. Save your first memory:"
echo "     ${GREEN}ironmemory add \"My first memory\"${NC}"
echo ""
echo "  3. Connect to Claude (add to ~/.claude/mcp.json):"
echo "     ${GREEN}ironmemory mcp${NC}"
echo ""
echo "  📖 Docs:    https://ironmemory.dev/docs"
echo "  💎 Pro:     https://ironmemory.dev/pro"
echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

# ── Auto-run setup if interactive ───────────────────────────────────────────
if [ -t 0 ]; then
    read -r -p "Run setup now? (y/N) " REPLY
    if [[ "$REPLY" =~ ^[Yy]$ ]]; then
        ironmemory setup
    fi
fi
