#!/usr/bin/env bash
# ============================================================
#  robotWriter v3.0.0 — 一键安装部署脚本
# ============================================================
#  用法:
#    bash setup.sh              # 默认：最小安装
#    bash setup.sh --minimal    # 最小安装（仅 Web + 人脸 + 手写板）
#    bash setup.sh --full       # 完整安装（含书法流水线 conda 环境）
#    bash setup.sh --check      # 仅检查环境，不安装
#    bash setup.sh --help       # 显示帮助
# ============================================================

set -e

# ── 颜色输出 ──
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; NC='\033[0m'; BOLD='\033[1m'

info()  { echo -e "${GREEN}[INFO]${NC}  $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }
step()  { echo -e "\n${BLUE}${BOLD}=== $1 ===${NC}\n"; }
check_ok()   { echo -e "  ${GREEN}[OK]${NC} $1"; }
check_fail() { echo -e "  ${RED}[FAIL]${NC} $1"; }
check_warn() { echo -e "  ${YELLOW}[WARN]${NC} $1"; }

# ── 解析参数 ──
MODE="minimal"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --full|-f)     MODE="full"; shift ;;
        --minimal|-m)  MODE="minimal"; shift ;;
        --check|-c)    MODE="check"; shift ;;
        --help|-h)
            echo "用法: bash setup.sh [选项]"
            echo ""
            echo "选项:"
            echo "  --full, -f     完整安装（含书法流水线 conda 环境配置）"
            echo "  --minimal, -m  最小安装（仅 Web 服务 + 人脸 + 手写板，默认）"
            echo "  --check, -c    仅检查环境依赖，不执行安装"
            echo "  --help, -h     显示此帮助信息"
            echo ""
            echo "示例:"
            echo "  bash setup.sh              # 最小安装"
            echo "  bash setup.sh --full       # 完整安装"
            echo "  bash setup.sh --check      # 仅检查环境"
            exit 0
            ;;
        *) error "未知参数: $1"; exit 1 ;;
    esac
done

# ── 获取脚本所在目录 ──
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SERVER_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo ""
echo -e "${BLUE}${BOLD}╔══════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}${BOLD}║     robotWriter v3.0.0  一键安装部署脚本             ║${NC}"
echo -e "${BLUE}${BOLD}║     安装模式: ${MODE}                                  ║${NC}"
echo -e "${BLUE}${BOLD}╚══════════════════════════════════════════════════════╝${NC}"
echo ""

# ═══════════════════════════════════════════════════════════
#  1. 系统环境检测
# ═══════════════════════════════════════════════════════════
step "1/7 系统环境检测"

# Python 版本
PYTHON_BIN=""
for py in python3 python3.10 python3.9 python3.8 python; do
    if command -v $py &>/dev/null; then
        PY_VER=$($py --version 2>&1 | grep -oP '\d+\.\d+')
        MAJOR=$(echo "$PY_VER" | cut -d. -f1)
        MINOR=$(echo "$PY_VER" | cut -d. -f2)
        if [ "$MAJOR" -ge 3 ] && [ "$MINOR" -ge 8 ]; then
            PYTHON_BIN=$py
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    error "未找到 Python >= 3.8，请先安装 Python 3.8+"
    exit 1
fi
check_ok "Python: $($PYTHON_BIN --version)"

# pip
if ! command -v pip3 &>/dev/null && ! command -v pip &>/dev/null; then
    error "未找到 pip，请先安装 pip"
    exit 1
fi
PIP_BIN="pip3"
command -v pip3 &>/dev/null || PIP_BIN="pip"
check_ok "pip: $($PIP_BIN --version | head -1)"

# 操作系统
if [ -f /etc/os-release ]; then
    . /etc/os-release
    check_ok "操作系统: $NAME $VERSION_ID"
else
    check_warn "无法检测操作系统版本"
fi

# 磁盘空间
AVAIL_SPACE=$(df -BG "$SCRIPT_DIR" | tail -1 | awk '{print $4}' | sed 's/G//')
if [ "$AVAIL_SPACE" -lt 5 ]; then
    warn "磁盘可用空间不足 5GB (当前: ${AVAIL_SPACE}GB)，安装可能失败"
else
    check_ok "磁盘空间: ${AVAIL_SPACE}GB 可用"
fi

# ═══════════════════════════════════════════════════════════
#  2. 串口设备与权限
# ═══════════════════════════════════════════════════════════
step "2/7 串口设备检查"

SERIAL_DEVICES=$(ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || true)
if [ -z "$SERIAL_DEVICES" ]; then
    check_warn "未检测到串口设备 (/dev/ttyUSB* 或 /dev/ttyACM*)"
    warn "请确认机械臂已连接到 USB 端口"
else
    for dev in $SERIAL_DEVICES; do
        if [ -r "$dev" ] && [ -w "$dev" ]; then
            check_ok "串口设备: $dev (可读写)"
        else
            check_fail "串口设备: $dev (权限不足)"
            warn "请运行: sudo usermod -a -G dialout $USER && sudo chmod 666 $dev"
        fi
    done
fi

# dialout 组权限
if groups "$USER" | grep -qE '\bdialout\b'; then
    check_ok "用户已在 dialout 组中"
else
    check_fail "用户不在 dialout 组中"
    if [ "$MODE" != "check" ]; then
        warn "正在将用户添加到 dialout 组..."
        sudo usermod -a -G dialout "$USER" 2>/dev/null || warn "请手动运行: sudo usermod -a -G dialout $USER"
    fi
fi

# ═══════════════════════════════════════════════════════════
#  3. 安装 Python 依赖
# ═══════════════════════════════════════════════════════════
step "3/7 安装 Python 依赖"

if [ "$MODE" = "check" ]; then
    info "检查模式，跳过安装"
    echo ""
    echo "核心依赖检查:"
    for pkg in fastapi uvicorn cv2 numpy PIL serial torch mediapipe scipy; do
        if $PYTHON_BIN -c "import $pkg" 2>/dev/null; then
            check_ok "$pkg"
        else
            check_fail "$pkg"
        fi
    done
else
    info "安装 pip 依赖包..."
    $PIP_BIN install --upgrade pip -q 2>/dev/null || true
    if [ -f "$SCRIPT_DIR/requirements.txt" ]; then
        $PIP_BIN install -r "$SCRIPT_DIR/requirements.txt"
        check_ok "pip 依赖安装完成"
    else
        error "未找到 requirements.txt"
        exit 1
    fi
fi

# ═══════════════════════════════════════════════════════════
#  4. 检查外部依赖项目
# ═══════════════════════════════════════════════════════════
step "4/7 外部依赖项目检查"

# faceWrite
FACEWRITE_DIR="$SERVER_ROOT/faceWrite"
if [ -d "$FACEWRITE_DIR" ]; then
    check_ok "faceWrite 目录: $FACEWRITE_DIR"
    
    # 检查关键文件
    FACE_FILES_OK=true
    for f in "Face_Recognition.py" "SimplePipe.py" "Pic2Gcode.py"; do
        if [ -f "$FACEWRITE_DIR/$f" ]; then
            check_ok "  $f"
        else
            check_fail "  $f (缺失)"
            FACE_FILES_OK=false
        fi
    done
    
    # 检查权重
    WEIGHTS_DIR="$FACEWRITE_DIR/weights/mobilenet_celeba_512"
    if [ -d "$WEIGHTS_DIR" ]; then
        check_ok "  weights/mobilenet_celeba_512/"
    else
        check_warn "  weights/mobilenet_celeba_512/ (缺失，将使用纯 OpenCV 后备方案)"
    fi
    
    # 检查 onnx 模型
    if [ -f "$FACEWRITE_DIR/face_detection_yunet_2023mar.onnx" ]; then
        check_ok "  face_detection_yunet_2023mar.onnx"
    else
        check_warn "  face_detection_yunet_2023mar.onnx (缺失)"
    fi
else
    check_fail "faceWrite 目录不存在: $FACEWRITE_DIR"
    warn "人脸素描模式将不可用"
    warn "请确保 faceWrite 目录位于: $FACEWRITE_DIR"
fi

# write (仅完整安装时需要)
WRITE_DIR="$SERVER_ROOT/write"
if [ -d "$WRITE_DIR" ]; then
    check_ok "write 目录: $WRITE_DIR"
    
    # check .venv
    VENV_PYTHON="$WRITE_DIR/.venv/bin/python"
    if [ -f "$VENV_PYTHON" ]; then
        check_ok "  .venv Python: $VENV_PYTHON"
        
        # 检查关键包
        VENV_PKGS=$("$VENV_PYTHON" -c "import tensorflow; print('tf ok')" 2>/dev/null || echo "tf missing")
        if [ "$VENV_PKGS" = "tf ok" ]; then
            check_ok "  TensorFlow (在 .venv 中)"
        else
            check_warn "  TensorFlow 不可用（书法管线将无法运行）"
        fi
    else
        check_fail "  .venv Python 不存在: $VENV_PYTHON"
        if [ "$MODE" = "full" ]; then
            warn "书法流水线需要 write/.venv/ conda 环境"
        fi
    fi
    
    # check seq_extract
    if [ -d "$WRITE_DIR/seq_extract" ]; then
        check_ok "  seq_extract/ 目录存在"
    else
        check_fail "  seq_extract/ 目录不存在"
    fi
    
    # check rl_finetune
    if [ -d "$WRITE_DIR/rl_finetune/result" ]; then
        RL_MODELS=$(find "$WRITE_DIR/rl_finetune/result" -name "*.pth" 2>/dev/null | wc -l)
        if [ "$RL_MODELS" -gt 0 ]; then
            check_ok "  RL 模型: $RL_MODELS 个 .pth 文件"
        else
            check_warn "  RL 模型: 未找到 .pth 文件"
        fi
    else
        check_warn "  rl_finetune/result/ 目录不存在"
    fi
else
    check_fail "write 目录不存在: $WRITE_DIR"
    warn "书法轨迹/文字绘/名句模式将不可用"
fi

# ═══════════════════════════════════════════════════════════
#  5. 目录初始化
# ═══════════════════════════════════════════════════════════
step "5/7 创建运行时目录"

if [ "$MODE" != "check" ]; then
    mkdir -p "$SCRIPT_DIR/outputs"
    mkdir -p "$SCRIPT_DIR/uploads"
    check_ok "outputs/ 目录已创建"
    check_ok "uploads/ 目录已创建"
fi

# ═══════════════════════════════════════════════════════════
#  6. 字体文件检查
# ═══════════════════════════════════════════════════════════
step "6/7 字体文件检查"

TTF_DIR="$SCRIPT_DIR/ttf"
FONT_COUNT=$(find "$TTF_DIR" -name "*.ttf" -o -name "*.otf" -o -name "*.ttc" 2>/dev/null | wc -l)
if [ "$FONT_COUNT" -gt 0 ]; then
    check_ok "找到 $FONT_COUNT 个字体文件:"
    find "$TTF_DIR" -name "*.ttf" -o -name "*.otf" -o -name "*.ttc" 2>/dev/null | while read f; do
        echo "    - $(basename "$f")"
    done
else
    check_warn "ttf/ 目录中没有字体文件"
    warn "文字绘和名句模式需要 TTF 字体"
    warn "请将 .ttf 字体文件放入: $TTF_DIR/"
fi

# ═══════════════════════════════════════════════════════════
#  7. 摄像头检查
# ═══════════════════════════════════════════════════════════
step "7/7 摄像头检查"

CAMERA_DEVICES=$(ls /dev/video* 2>/dev/null || true)
if [ -z "$CAMERA_DEVICES" ]; then
    check_warn "未检测到摄像头设备 (/dev/video*)"
else
    for dev in $CAMERA_DEVICES; do
        if [ -r "$dev" ]; then
            # 尝试获取设备信息
            DEV_INFO=""
            if command -v v4l2-ctl &>/dev/null; then
                DEV_INFO=$(v4l2-ctl -d "$dev" --info 2>/dev/null | grep "Card type" | cut -d: -f2 | xargs || echo "")
            fi
            check_ok "摄像头: $dev ${DEV_INFO}"
        else
            check_fail "摄像头: $dev (无读取权限)"
        fi
    done
fi

# ── 安装 v4l-utils ──
if [ "$MODE" != "check" ]; then
    if ! command -v v4l2-ctl &>/dev/null; then
        warn "v4l-utils 未安装，正在安装..."
        sudo apt-get update -qq && sudo apt-get install -y -qq v4l-utils 2>/dev/null || warn "请手动安装: sudo apt install v4l-utils"
    fi
fi

# ═══════════════════════════════════════════════════════════
#  完成
# ═══════════════════════════════════════════════════════════

echo ""
echo -e "${BLUE}${BOLD}╔══════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}${BOLD}║              安装完成！                              ║${NC}"
echo -e "${BLUE}${BOLD}╚══════════════════════════════════════════════════════╝${NC}"
echo ""

if [ "$MODE" = "check" ]; then
    info "环境检查完成。如需安装，请运行:"
    echo "    bash setup.sh --minimal    (最小安装)"
    echo "    bash setup.sh --full       (完整安装)"
    exit 0
fi

# 生成启动脚本
cat > "$SCRIPT_DIR/start.sh" << 'STARTEOF'
#!/usr/bin/env bash
# robotWriter 启动脚本（由 setup.sh 自动生成）
cd "$(dirname "${BASH_SOURCE[0]}")"
echo "[robotWriter] 启动服务器..."
python3 run.py
STARTEOF
chmod +x "$SCRIPT_DIR/start.sh"

info "已生成启动脚本: start.sh"
echo ""
echo -e "${BOLD}启动方式:${NC}"
echo "  cd $SCRIPT_DIR"
echo "  bash start.sh"
echo ""
echo -e "  或直接: ${BOLD}python3 $SCRIPT_DIR/run.py${NC}"
echo ""
echo -e "${BOLD}访问地址:${NC}  http://localhost:8080"
echo ""

# 功能可用性摘要
echo -e "${BOLD}功能可用性摘要:${NC}"
echo "  ----------------------------------------"

# 人脸模式
if [ -d "$FACEWRITE_DIR" ] && [ -f "$FACEWRITE_DIR/Face_Recognition.py" ]; then
    echo -e "  人脸素描:    ${GREEN}可用${NC}"
else
    echo -e "  人脸素描:    ${RED}不可用${NC} (缺少 faceWrite)"
fi

# 书法模式
if [ -f "$WRITE_DIR/.venv/bin/python" ]; then
    echo -e "  书法轨迹:    ${GREEN}可用${NC}"
else
    echo -e "  书法轨迹:    ${YELLOW}不可用${NC} (缺少 .venv)"
fi

# 文字模式
if [ "$FONT_COUNT" -gt 0 ]; then
    echo -e "  文字绘:      ${GREEN}可用${NC} ($FONT_COUNT 个字体)"
else
    echo -e "  文字绘:      ${YELLOW}不可用${NC} (缺少字体文件)"
fi

# 手写板
echo -e "  手写板:      ${GREEN}可用${NC}"

# 机械臂
if [ -n "$SERIAL_DEVICES" ]; then
    echo -e "  机械臂:      ${GREEN}已检测到串口${NC}"
else
    echo -e "  机械臂:      ${YELLOW}未检测到串口设备${NC}"
fi

echo "  ----------------------------------------"
echo ""

# 串口权限提醒
if ! groups "$USER" | grep -qE '\bdialout\b'; then
    warn "重要: 请重新登录以使 dialout 组权限生效，或运行:"
    echo "    sudo chmod 666 /dev/ttyUSB0  (临时方案)"
    echo "    newgrp dialout               (当前会话生效)"
fi
