// ═══════════════════════════════════════════════════════
//  全局状态
// ═══════════════════════════════════════════════════════
const STATE = {
    activeTab: 'face',
    robotConnected: false,
    streaming: false,
    calliRunning: false,
    canvasSize: 800,
    currentStroke: [],
    strokes: [],
    isDrawing: false,
    ws: null,
    wsConnected: false,
    calibrated: false,          // 工作原点已设定
    workHeightSet: false,       // 纸面高度已设定
    connectedPort: '',          // 当前连接的串口路径
    cameraSource: 'server',     // 'server' | 'local'
    localStream: null,          // 本地摄像头 MediaStream
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// ═══════════════════════════════════════════════════════
//  工具函数
// ═══════════════════════════════════════════════════════
function toast(msg, type) {
    type = type || 'info';
    var el = document.createElement('div');
    el.className = 'toast ' + type;
    el.textContent = msg;
    document.body.appendChild(el);
    setTimeout(function(){ el.remove(); }, 3000);
}

function formatTime(ts) {
    var d = new Date(ts * 1000);
    return d.toLocaleTimeString('zh-CN', { hour12: false });
}

function downloadText(content, filename) {
    var blob = new Blob([content], { type: 'text/plain' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url; a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
}

// ═══════════════════════════════════════════════════════
//  折子（折叠面板）切换
// ═══════════════════════════════════════════════════════
function toggleFolio(header) {
    var folio = header.parentElement;
    if (folio) folio.classList.toggle('folio--open');
}

// ═══════════════════════════════════════════════════════
//  Tab 切换
// ═══════════════════════════════════════════════════════
function initTabs() {
    $$('.tab-btn').forEach(function(btn) {
        btn.addEventListener('click', function() {
            switchTab(btn.dataset.tab);
        });
    });
}

function switchTab(tab) {
    STATE.activeTab = tab;

    // Tab 按钮状态
    $$('.tab-btn').forEach(function(b) {
        b.classList.toggle('active', b.dataset.tab === tab);
    });

    // 左侧面板内容
    $$('.tab-content').forEach(function(c) {
        c.style.display = (c.id === 'tab-' + tab) ? 'block' : 'none';
    });

    // 中间区域内容
    $$('.center-content').forEach(function(c) {
        c.classList.toggle('active', c.id === 'center-' + tab);
    });

    if (tab === 'draw') initDrawCanvas();
    if (tab === 'calli') updateCalliStatus();
}

// ═══════════════════════════════════════════════════════
//  WebSocket
// ═══════════════════════════════════════════════════════
function initWebSocket() {
    var protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    var wsUrl = protocol + '//' + location.host + '/ws';

    function connect() {
        STATE.ws = new WebSocket(wsUrl);
        STATE.ws.onopen = function() {
            STATE.wsConnected = true;
            console.log('[WS] 已连接');
        };
        STATE.ws.onmessage = function(evt) {
            try {
                var msg = JSON.parse(evt.data);
                handleWSMessage(msg);
            } catch(e) {
                console.error('[WS] 解析错误:', e);
            }
        };
        STATE.ws.onclose = function() {
            STATE.wsConnected = false;
            console.log('[WS] 断开，3秒后重连...');
            setTimeout(connect, 3000);
        };
        STATE.ws.onerror = function(e) {
            console.error('[WS] 错误:', e);
        };
    }
    connect();
}

function handleWSMessage(msg) {
    var type = msg.type, data = msg.data;
    switch(type) {
        case 'init':
            STATE.strokes = (data.handwriting && data.handwriting.strokes) || [];
            STATE.streaming = data.streaming || false;
            if (typeof data.robot_connected !== 'undefined') {
                STATE.robotConnected = data.robot_connected;
            }
            if (typeof data.calibrated !== 'undefined') STATE.calibrated = data.calibrated;
            if (typeof data.work_height !== 'undefined') STATE.workHeightSet = true;
            updateRobotUI();
            if (STATE.activeTab === 'draw') redrawCanvas();
            if (data.calli_running) { STATE.calliRunning = true; updateCalliStatus(); }
            // 加载最近日志
            if (data.recent_logs && data.recent_logs.length > 0) {
                var panel = $('#logPanel');
                if (panel) panel.innerHTML = '';
                data.recent_logs.forEach(function(entry) { appendLog(entry); });
            }
            break;
        case 'log':
            appendLog(data);
            if (data && data.timestamp) _lastLogTs = data.timestamp;
            break;
        case 'log_batch':
            if (data && Array.isArray(data)) {
                data.forEach(function(entry) { appendLog(entry); });
                var last = data[data.length - 1];
                if (last && last.timestamp) _lastLogTs = last.timestamp;
            }
            break;
        case 'status':
            if (data && data.type === 'connected') {
                STATE.robotConnected = true;
                STATE.connectedPort = data.port || STATE.connectedPort;
            }
            else if (data && data.type === 'disconnected') {
                STATE.robotConnected = false;
                STATE.calibrated = false;
                STATE.workHeightSet = false;
            }
            // 同步校准状态
            if (data && typeof data.calibrated !== 'undefined') STATE.calibrated = data.calibrated;
            if (data && typeof data.work_height !== 'undefined') STATE.workHeightSet = true;
            updateRobotUI();
            break;
        case 'canvas_update':
            STATE.strokes = (data && data.strokes) || [];
            if (STATE.activeTab === 'draw') redrawCanvas();
            break;
        case 'canvas_clear':
            STATE.strokes = [];
            if (STATE.activeTab === 'draw') redrawCanvas();
            break;
        case 'gcode_update':
            updateGCodeDisplay((data && data.gcode) || '');
            break;
        case 'streaming_toggle':
            STATE.streaming = (data && data.enabled) || false;
            updateStreamBtn();
            break;
        case 'calli_complete':
            STATE.calliRunning = false;
            if (data && data.gcode) updateGCodeDisplay(data.gcode);
            updateCalliStatus();
            toast((data && data.message) || '流水线完成', data && data.success ? 'success' : 'error');
            break;
        case 'calli_error':
            STATE.calliRunning = false;
            updateCalliStatus();
            toast((data && data.error) || '流水线错误', 'error');
            break;
        case 'calli_progress':
            if (data) showProgress(data.stage, data.cur, data.total, data.msg);
            break;
        case 'poem_complete':
            clearInterval(_poemPollTimer);
            if (data) handlePoemResult(data);
            break;
        case 'poem_error':
            clearInterval(_poemPollTimer);
            toast((data && data.error) || '生成失败', 'error');
            var pp = $('#poemProgress'); if(pp) pp.style.display = 'none';
            var pb = $('#btnPoemGenerate'); if(pb) pb.disabled = false;
            break;
        case 'text_complete':
            clearInterval(_textPollTimer);
            if (data) handleTextResult(data);
            break;
        case 'text_error':
            clearInterval(_textPollTimer);
            toast((data && data.error) || '生成失败', 'error');
            var tp = $('#textProgress'); if(tp) tp.style.display = 'none';
            var tb = $('#btnTextGenerate'); if(tb) tb.disabled = false;
            break;
        case 'pong': break;
    }
}

function wsSend(data) {
    if (STATE.ws && STATE.ws.readyState === WebSocket.OPEN) {
        STATE.ws.send(JSON.stringify(data));
    }
}

// ═══════════════════════════════════════════════════════
//  日志
// ═══════════════════════════════════════════════════════
function appendLog(entry) {
    var panel = $('#logPanel');
    if (!panel) return;
    // 首次收到日志时清空占位文字
    if (panel.children.length === 1 && panel.children[0].classList.contains('empty-text')) {
        panel.innerHTML = '';
    }
    var ts = formatTime(entry.timestamp);
    var line = document.createElement('div');
    line.className = 'log-entry ' + (entry.level || 'INFO');
    line.textContent = '[' + ts + '] [' + (entry.level || '?') + '] ' + entry.message;
    if (entry.detail) line.textContent += ' — ' + entry.detail;
    panel.appendChild(line);
    panel.scrollTop = panel.scrollHeight;
    while (panel.children.length > 300) panel.firstChild.remove();
}

// 日志轮询降级：每5秒拉取一次 /api/logs，WebSocket 坏了也不丢日志
var _logPollTimer = null;
var _lastLogTs = 0;  // 上次收到的最后一条日志时间戳，用于增量拉取
function startLogPolling() {
    if (_logPollTimer) return;
    _logPollTimer = setInterval(function() {
        fetch('/api/logs?limit=100').then(function(r) { return r.json(); }).then(function(data) {
            if (!data || !data.logs) return;
            var newLogs = data.logs.filter(function(e) { return e.timestamp > _lastLogTs; });
            if (newLogs.length > 0) {
                newLogs.forEach(function(e) { appendLog(e); });
                _lastLogTs = newLogs[newLogs.length - 1].timestamp;
            }
        }).catch(function(){});
    }, 5000);
}
// 页面加载时启动轮询
startLogPolling();

// ═══════════════════════════════════════════════════════
//  机器人 UI 更新
// ═══════════════════════════════════════════════════════
function updateRobotUI() {
    var dot = $('#robotStatusDot');
    var label = $('#robotStatusLabel');
    if (dot) dot.className = 'status-dot ' + (STATE.robotConnected ? 'online' : 'offline');
    if (label) label.textContent = STATE.robotConnected ? '已连接' : '待连接';
    updateControlLocks();
}

// ═══════════════════════════════════════════════════════
//  控件锁定管理
// ═══════════════════════════════════════════════════════
function updateControlLocks() {
    var banner = $('#lockBanner');
    var bannerText = $('#lockBannerText');
    var allCtlGroups = $$('.robot-ctl-group');
    var allCtlBtns = $$('.robot-ctl');

    // 判断锁定级别
    if (!STATE.robotConnected) {
        // 未连接：锁全部
        if (banner) { banner.style.display = 'flex'; banner.className = 'lock-banner'; }
        if (bannerText) bannerText.textContent = '请先连接机械臂，选择串口后点击"连接"';
        allCtlGroups.forEach(function(g) { g.classList.add('robot-ctl-group--locked'); });
        allCtlBtns.forEach(function(b) { b.classList.add('robot-ctl--locked'); b.disabled = true; });
    } else if (!STATE.calibrated || !STATE.workHeightSet) {
        // 已连接但未校准
        var missing = [];
        if (!STATE.calibrated) missing.push('工作原点');
        if (!STATE.workHeightSet) missing.push('纸面高度');
        if (banner) { banner.style.display = 'flex'; banner.className = 'lock-banner'; }
        if (bannerText) bannerText.textContent = '请先校准：' + missing.join('、') + '（移动到位后点击"设当前为原点"和"设定"纸面高度）';
        allCtlGroups.forEach(function(g) { g.classList.add('robot-ctl-group--locked'); });
        allCtlBtns.forEach(function(b) { b.classList.add('robot-ctl--locked'); b.disabled = true; });

        // 但步进、回零、急停在已连接时可用（用于移动到校准位置）
        var stepSel = $('#stepDistance');
        if (stepSel) { stepSel.classList.remove('robot-ctl--locked'); stepSel.disabled = false; }
        var btnHome = $('#btnHome'), btnEstop = $('#btnEstop');
        if (btnHome) { btnHome.classList.remove('robot-ctl--locked'); btnHome.disabled = false; }
        if (btnEstop) { btnEstop.classList.remove('robot-ctl--locked'); btnEstop.disabled = false; }
        // 方向键也允许在已连接但未校准时使用
        $$('.dpad__btn--up,.dpad__btn--down,.dpad__btn--left,.dpad__btn--right,.dpad__btn--zup,.dpad__btn--zdn').forEach(function(b) {
            b.classList.remove('robot-ctl--locked'); b.disabled = false;
        });
        $$('.dpad').forEach(function(d) { d.classList.remove('robot-ctl-group--locked'); });
        // 设定原点和纸面高度的按钮也保持可用
        var btnSetOrigin = $('#btnSetOrigin'), btnSetWH = $('#btnSetWorkHeight'), whInput = $('#workHeightInput');
        if (btnSetOrigin) { btnSetOrigin.classList.remove('robot-ctl--locked'); btnSetOrigin.disabled = false; }
        if (btnSetWH) { btnSetWH.classList.remove('robot-ctl--locked'); btnSetWH.disabled = false; }
        if (whInput) { whInput.classList.remove('robot-ctl--locked'); whInput.disabled = false; }
    } else {
        // 已连接且已校准：解锁全部
        if (banner) { banner.style.display = 'flex'; banner.className = 'lock-banner lock-banner--ok'; }
        if (bannerText) bannerText.textContent = '已就绪 — 所有控制已解锁，可正常操作';
        allCtlGroups.forEach(function(g) { g.classList.remove('robot-ctl-group--locked'); });
        allCtlBtns.forEach(function(b) { b.classList.remove('robot-ctl--locked'); b.disabled = false; });
    }
}

function updateStreamBtn() {
    var btn = $('#btnStream');
    if (!btn) return;
    if (STATE.streaming) {
        btn.innerHTML = '<span class="font-calligraphy-xing">停止实时传输</span>';
        btn.className = 'btn btn-ink--light btn-block';
    } else {
        btn.innerHTML = '<span class="font-calligraphy-xing">开始实时传输</span>';
        btn.className = 'btn btn-seal btn-block';
    }
}

// ═══════════════════════════════════════════════════════
//  机器人 API 调用
// ═══════════════════════════════════════════════════════
async function robotConnect() {
    if (STATE.robotConnected) { toast('机械臂已连接', 'info'); return; }
    var port = ($('#robotPort') || {}).value || '';
    if (!port) { toast('请选择串口', 'error'); return; }

    var btn = document.querySelector('button[onclick="robotConnect()"]');
    if (btn) { btn.disabled = true; btn.textContent = '连接中…'; }

    try {
        var resp = await fetch('/api/robot/connect', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ port: port }),
        });
        var data = await resp.json();
        if (data.success) { STATE.robotConnected = true; STATE.connectedPort = port; updateRobotUI(); toast('已连接: ' + port, 'success'); }
        else { toast('连接失败: ' + (data.detail || '未知错误'), 'error'); }
    } catch(e) { toast('连接出错: ' + e.message, 'error'); }
    finally {
        if (btn) { btn.disabled = false; btn.textContent = '连接'; }
    }
}

async function robotDisconnect() {
    await fetch('/api/robot/disconnect', { method: 'POST' });
    STATE.robotConnected = false;
    STATE.connectedPort = '';
    STATE.calibrated = false;
    STATE.workHeightSet = false;
    updateRobotUI();
    toast('已断开', 'info');
}

async function robotHome() {
    if (!STATE.robotConnected) { toast('请先连接', 'error'); return; }
    await fetch('/api/robot/home', { method: 'POST' });
    toast('正在归零…', 'info');
}

async function robotEstop() {
    await fetch('/api/robot/estop', { method: 'POST' });
    toast('已触发急停!', 'error');
}

async function robotMove(dx, dy, dz) {
    try {
        var resp = await fetch('/api/robot/move', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ dx: dx, dy: dy, dz: dz, feed: 3000 }),
        });
        if (!resp.ok) {
            var err = await resp.json().catch(function(){ return {detail:'未知错误'}; });
            toast('移动失败: ' + (err.detail || '请先连接机械臂'), 'error');
        }
    } catch(e) {
        toast('通信错误: ' + e.message, 'error');
    }
}

// 步进移动：读取步距选择器 × 方向值 → 调用 robotMove
function robotStep(dx, dy, dz) {
    var sel = document.getElementById('stepDistance');
    var step = sel ? parseFloat(sel.value) || 5 : 5;
    robotMove(dx * step, dy * step, dz * step);
}

function updateStepDisplay() {
    var sel = document.getElementById('stepDistance');
    var display = document.getElementById('stepDisplay');
    if (sel && display) display.textContent = (parseFloat(sel.value)||5) + 'mm';
}

function updateStepDisplay() {
    var step = ($('#stepDistance') || {}).value || '5';
    var display = $('#stepDisplay');
    if (display) display.textContent = step + 'mm';
}

async function robotSetOrigin() {
    if (!STATE.robotConnected) { toast('请先连接', 'error'); return; }
    await fetch('/api/robot/set-origin', { method: 'POST' });
    STATE.calibrated = true;
    updateControlLocks();
    toast('原点已设定', 'success');
}

async function robotSetWorkHeight() {
    var h = parseFloat(($('#workHeightInput') || {}).value || 0);
    await fetch('/api/robot/work-height', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ height: h }),
    });
    STATE.workHeightSet = true;
    updateControlLocks();
    toast('纸面高度已设为: ' + h + ' mm', 'success');
}

async function robotExecuteGCode() {
    var gcode = ($('#gcodeDisplay') || {}).textContent || '';
    if (!gcode) { toast('请先生成 G-code', 'error'); return; }
    if (!STATE.robotConnected) { toast('机械臂未连接', 'error'); return; }
    await fetch('/api/robot/execute-gcode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ gcode: gcode, line_delay: 0.05 }),
    });
    toast('G-code 执行中…', 'info');
}

// 手动发送单条 GCode 指令
async function gcodeSendCmd() {
    var input = document.getElementById('gcodeCmdInput');
    if (!input) return;
    var cmd = input.value.trim();
    if (!cmd) return;
    if (!STATE.robotConnected) { toast('机械臂未连接', 'error'); return; }
    try {
        var resp = await fetch('/api/robot/send-command', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ command: cmd }),
        });
        var data = await resp.json();
        if (data.success) {
            input.value = '';
            toast('已发送: ' + cmd, 'success');
        } else {
            toast('发送失败', 'error');
        }
    } catch(e) {
        toast('通信错误: ' + e.message, 'error');
    }
}

async function refreshPorts() {
    try {
        var resp = await fetch('/api/robot/ports');
        var data = await resp.json();
        var select = $('#robotPort');
        if (select) {
            var currentValue = select.value;
            // 如果当前已连接，保留已连接端口的值不被覆盖
            if (STATE.connectedPort && STATE.robotConnected) {
                currentValue = STATE.connectedPort;
            }
            select.innerHTML = '<option value="">— 选择串口 —</option>';
            (data.ports || []).forEach(function(p) {
                var opt = document.createElement('option');
                opt.value = p.device;
                opt.textContent = p.device + ' — ' + (p.description || '');
                select.appendChild(opt);
            });
            // 恢复之前的选中值（已连接串口 或 用户手动选择的）
            if (currentValue) select.value = currentValue;
        }
    } catch(e) { console.error('获取串口列表失败:', e); }
}

// ═══════════════════════════════════════════════════════
//  G-code 显示
// ═══════════════════════════════════════════════════════
function updateGCodeDisplay(gcode) {
    var display = $('#gcodeDisplay');
    var stats = $('#gcodeStats');
    if (display) display.textContent = gcode || '等待生成…';
    if (stats) {
        var lines = gcode ? gcode.split('\n').length : 0;
        var chars = gcode ? gcode.length : 0;
        stats.textContent = lines + ' 行 · ' + chars + ' 字';
    }
}

function downloadGCode() {
    var gcode = ($('#gcodeDisplay') || {}).textContent || '';
    if (!gcode || gcode === '等待生成…') { toast('请先生成 G-code', 'error'); return; }
    var ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    downloadText(gcode, 'mobi_' + ts + '.gcode');
    toast('G-code 已下载', 'success');
}

// ═══════════════════════════════════════════════════════
//  Tab 1: 传神写照 — 人脸 → 素描 → G-code
// ═══════════════════════════════════════════════════════
async function faceUpload(file) {
    var formData = new FormData();
    formData.append('file', file);
    // 背景替换开关
    var bgCb = $('#faceBgRemoval');
    if (bgCb && bgCb.checked) formData.append('bg_removal', 'true');
    try {
        var resp = await fetch('/api/face/upload', {
            method: 'POST',
            body: formData,
        });
        // 检查 HTTP 状态码
        if (!resp.ok) {
            var errText = await resp.text();
            // 尝试从 JSON 错误中提取信息
            try {
                var errJson = JSON.parse(errText);
                toast('上传失败: ' + (errJson.detail || '服务器错误 ' + resp.status), 'error');
            } catch(_) {
                toast('上传失败: 服务器错误 (' + resp.status + ')', 'error');
            }
            return;
        }
        var data = await resp.json();
        if (data.success) {
            updateGCodeDisplay(data.gcode || '');
            if (data.preview_image) showPreview(data.preview_image, 'facePreview');
            if (data.intermediate_images && data.intermediate_images.face) {
                showPreview(data.intermediate_images.face, 'faceCropPreview');
            }
            toast(data.message || '素描生成成功', 'success');
        } else {
            toast(data.message || '素描生成失败', 'error');
        }
    } catch(e) {
        toast('上传失败: ' + e.message, 'error');
    }
}

function showPreview(b64data, containerId) {
    var container = $('#' + containerId);
    if (container) {
        container.innerHTML = '<img src="data:image/png;base64,' + b64data + '" alt="预览" style="max-width:100%;max-height:200px;object-fit:contain;border-radius:2px">';
    }
}

// ═══════════════════════════════════════════════════════
//  Tab 2: 书法轨迹 — 图片 → AI提取 → G-code
// ═══════════════════════════════════════════════════════
async function calliUpload(file) {
    var formData = new FormData();
    formData.append('file', file);
    try {
        var resp = await fetch('/api/calligraphy/upload', {
            method: 'POST',
            body: formData,
        });
        var data = await resp.json();
        if (data.success) {
            var input = $('#calliImagePath');
            if (input) input.value = data.image_path;
            toast('已上传图片', 'success');
        }
    } catch(e) {
        toast('上传失败: ' + e.message, 'error');
    }
}

async function calliRun() {
    var imagePath = ($('#calliImagePath') || {}).value || '';
    if (!imagePath) { toast('请先上传翰墨', 'error'); return; }
    if (STATE.calliRunning) { toast('正在运行中…', 'info'); return; }
    try {
        var resp = await fetch('/api/calligraphy/run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image_path: imagePath }),
        });
        var data = await resp.json();
        if (data.success) {
            STATE.calliRunning = true;
            updateCalliStatus();
            toast('研墨启程', 'info');
        }
    } catch(e) {
        toast('启动失败: ' + e.message, 'error');
    }
}

function updateCalliStatus() {
    var status = $('#calliStatus');
    var progress = $('#calliProgress');
    if (status) {
        status.textContent = STATE.calliRunning ? '运行中…' : '就绪';
        status.style.color = STATE.calliRunning ? 'var(--gold)' : '';
    }
    if (progress) {
        progress.style.display = STATE.calliRunning ? 'block' : 'none';
    }
}

// 书法管线实时进度 — 适用所有Tab
var _progressTimer = null;
function showProgress(stage, cur, total, msg) {
    var el = $('#calliProgress');
    if (!el || el.offsetParent === null) el = $('#poemProgress');
    if (!el || el.offsetParent === null) el = $('#textProgress');
    if (!el) el = $('#poemProgress');

    if (!el) return;
    el.style.display = 'block';
    var pct = total > 0 ? Math.round(cur / total * 100) : 0;
    var stageLabel = {'render':'渲染','lstm':'LSTM轨迹','rl':'RL精调','gcode':'GCode','npz2npy':'坐标转换'}[stage] || stage;
    el.innerHTML = '<div class="progress-ink"><div class="progress-ink__fill" style="width:' + pct + '%"></div></div>' +
        '<p class="font-body-kai progress-text">' + stageLabel + ' [' + cur + '/' + total + '] ' + (msg || '') + '</p>';
}

async function checkCalliStatus() {
    try {
        var resp = await fetch('/api/calligraphy/status');
        var data = await resp.json();
        STATE.calliRunning = data.running;
        updateCalliStatus();
        if (data.result && data.result.gcode) {
            updateGCodeDisplay(data.result.gcode);
        }
    } catch(e) {}
}

// ═══════════════════════════════════════════════════════
//  Tab 3: 笔走龙蛇 — 手写板画布
// ═══════════════════════════════════════════════════════
function initDrawCanvas() {
    var canvas = $('#drawCanvas');
    if (!canvas || canvas.dataset.initialized) return;
    canvas.dataset.initialized = '1';
    canvas.width = STATE.canvasSize;
    canvas.height = STATE.canvasSize;

    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointerleave', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerUp);

    redrawCanvas();
}

function getCanvasPos(e) {
    var canvas = $('#drawCanvas');
    var rect = canvas.getBoundingClientRect();
    var scaleX = canvas.width / rect.width;
    var scaleY = canvas.height / rect.height;
    return {
        x: (e.clientX - rect.left) * scaleX,
        y: (e.clientY - rect.top) * scaleY,
        pressure: e.pressure || 0.5,
        x_tilt: e.tiltX || 0,
        y_tilt: e.tiltY || 0,
        rotation: 0,
    };
}

function onPointerDown(e) {
    STATE.isDrawing = true;
    var pos = getCanvasPos(e);
    STATE.currentStroke = [pos];
    STATE._lastSentPos = pos;  // 跟踪上次发送位置
    STATE._lastSendTs = Date.now();
    wsSend({ type: 'pointer_event', event: { type: 'down', x: pos.x, y: pos.y, pressure: pos.pressure, x_tilt: pos.x_tilt, y_tilt: pos.y_tilt, rotation: pos.rotation } });
    drawPoint(pos);
    var canvas = $('#drawCanvas');
    if (canvas) canvas.setPointerCapture(e.pointerId);
}

function onPointerMove(e) {
    if (!STATE.isDrawing) return;
    var pos = getCanvasPos(e);
    STATE.currentStroke.push(pos);
    drawLine(STATE.currentStroke);

    // 限流：距离太近或频率太高则跳过 WebSocket 发送
    var now = Date.now();
    var lastSent = STATE._lastSentPos || pos;
    var dx = pos.x - lastSent.x, dy = pos.y - lastSent.y;
    var dist = Math.sqrt(dx*dx + dy*dy);
    if (dist < 3 && (now - (STATE._lastSendTs || 0)) < 50) return;  // 距离<3px且间隔<50ms则跳过

    STATE._lastSentPos = pos;
    STATE._lastSendTs = now;
    wsSend({ type: 'pointer_event', event: { type: 'move', x: pos.x, y: pos.y, pressure: pos.pressure, x_tilt: pos.x_tilt, y_tilt: pos.y_tilt, rotation: pos.rotation } });
}

function onPointerUp(e) {
    if (!STATE.isDrawing) return;
    STATE.isDrawing = false;
    var pos = getCanvasPos(e);
    STATE.currentStroke.push(pos);
    wsSend({ type: 'pointer_event', event: { type: 'up', x: pos.x, y: pos.y, pressure: pos.pressure, x_tilt: pos.x_tilt, y_tilt: pos.y_tilt, rotation: pos.rotation } });
    STATE.strokes.push(STATE.currentStroke.slice());
    STATE.currentStroke = [];
    redrawCanvas();
}

// 画布渲染
function drawPoint(pos) {
    var cvs = $('#drawCanvas');
    var ctx = cvs && cvs.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#1a1a1a';
    var r = Math.max(1, pos.pressure * 8);
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, r, 0, Math.PI * 2);
    ctx.fill();
}

function drawLine(points) {
    if (points.length < 2) return;
    var cvs = $('#drawCanvas');
    var ctx = cvs && cvs.getContext('2d');
    if (!ctx) return;
    var last = points[points.length - 2];
    var curr = points[points.length - 1];
    ctx.strokeStyle = '#1a1a1a';
    ctx.lineWidth = Math.max(0.5, curr.pressure * 6);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(last.x, last.y);
    ctx.lineTo(curr.x, curr.y);
    ctx.stroke();
}

function redrawCanvas() {
    var cvs = $('#drawCanvas');
    var ctx = cvs && cvs.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, cvs.width, cvs.height);
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, cvs.width, cvs.height);

    STATE.strokes.forEach(function(stroke) {
        if (!stroke || stroke.length < 2) return;
        ctx.strokeStyle = '#1a1a1a';
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.beginPath();
        ctx.moveTo(stroke[0].x, stroke[0].y);
        for (var i = 1; i < stroke.length; i++) {
            var p = stroke[i];
            ctx.lineWidth = Math.max(0.5, p.pressure * 6);
            ctx.lineTo(p.x, p.y);
        }
        ctx.stroke();
    });
}

function drawClear() {
    fetch('/api/handwriting/clear', { method: 'POST' });
    STATE.strokes = [];
    STATE.currentStroke = [];
    redrawCanvas();
}

function drawUndo() {
    fetch('/api/handwriting/undo', { method: 'POST' });
    if (STATE.strokes.length > 0) STATE.strokes.pop();
    redrawCanvas();
}

async function drawGenerateGCode() {
    try {
        var resp = await fetch('/api/handwriting/generate', { method: 'POST' });
        var data = await resp.json();
        if (data.success && data.gcode) {
            updateGCodeDisplay(data.gcode);
            toast('G-code 已生成', 'success');
        }
    } catch(e) {
        toast('生成失败: ' + e.message, 'error');
    }
}

function drawToggleStreaming() {
    var newState = !STATE.streaming;
    fetch('/api/handwriting/streaming/toggle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: newState }),
    });
    STATE.streaming = newState;
    updateStreamBtn();
    toast(newState ? '实时传输已开启' : '实时传输已停止', 'info');
}

// ═══════════════════════════════════════════════════════
//  Tab 4: 文字绘 — 汉字输入 → 字体渲染 → G-code
// ═══════════════════════════════════════════════════════
var textFontsLoaded = false;

async function loadFontList() {
    if (textFontsLoaded) return;
    try {
        var resp = await fetch('/api/text/fonts');
        var data = await resp.json();
        if (data.success && data.fonts) {
            var select = $('#textFont');
            if (select) {
                select.innerHTML = '<option value="">-- 选择字体 --</option>';
                data.fonts.forEach(function(f) {
                    var opt = document.createElement('option');
                    opt.value = f.filename;
                    opt.textContent = f.name;
                    if (f.preview) opt.dataset.preview = f.preview;
                    select.appendChild(opt);
                });
            }
            textFontsLoaded = true;
        }
    } catch(e) {
        console.error('加载字体列表失败:', e);
    }
}

function textFontChanged() {
    var select = $('#textFont');
    var card = $('#fontPreviewCard');
    var body = $('#fontPreviewBody');
    if (!select || !card || !body) return;

    var filename = select.value;
    if (!filename) {
        card.style.display = 'none';
        return;
    }

    // 显示预览
    card.style.display = 'block';
    var selectedOpt = select.options[select.selectedIndex];
    var previewB64 = selectedOpt && selectedOpt.dataset.preview;

    if (previewB64) {
        body.innerHTML = '<img src="data:image/png;base64,' + previewB64 + '" alt="字体预览" style="max-width:100%;max-height:120px;object-fit:contain;">';
    } else {
        // 使用 API 获取实时预览
        body.innerHTML = '<span class="font-body-kai empty-text">加载中…</span>';
        var img = new Image();
        img.onload = function() {
            body.innerHTML = '';
            body.appendChild(img);
            img.style.maxWidth = '100%';
            img.style.maxHeight = '120px';
            img.style.objectFit = 'contain';
        };
        img.onerror = function() {
            body.innerHTML = '<span class="font-body-kai empty-text">预览不可用</span>';
        };
        img.src = '/api/text/font-preview/' + encodeURIComponent(filename) + '?text=永&size=120&t=' + Date.now();
    }

    // 输入框变化时也更新预览
    updateTextLivePreview();
}

function updateTextLivePreview() {
    var text = ($('#textInput') || {}).value || '';
    var font = ($('#textFont') || {}).value || '';
    if (!text || !font) return;

    var url = '/api/text/preview?text=' + encodeURIComponent(text) + '&font=' + encodeURIComponent(font) + '&size=400&t=' + Date.now();
    fetch(url).then(function(resp) {
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        return resp.json();
    }).then(function(data) {
        if (!data.success || !data.image) throw new Error(data.message || 'no image');
        var img = new Image();
        img.onload = function() {
            var container = $('#textPreview');
            if (container) {
                container.innerHTML = '';
                container.appendChild(img);
                container.className = '';
                img.style.maxWidth = '100%';
                img.style.maxHeight = '70vh';
                img.style.objectFit = 'contain';
                img.style.borderRadius = '2px';
                img.style.boxShadow = '0 2px 16px rgba(0,0,0,0.08)';
            }
        };
        img.src = 'data:image/png;base64,' + data.image;
    }).catch(function(err) {
        console.error('[updateTextLivePreview] 失败:', err);
    });
}

async function textGenerate() {
    var text = ($('#textInput') || {}).value || '';
    var font = ($('#textFont') || {}).value || '';
    var machineW = parseFloat(($('#textMachineW') || {}).value) || 100;
    var machineH = parseFloat(($('#textMachineH') || {}).value) || 100;
    var feedrate = parseInt(($('#textFeedrate') || {}).value) || 1500;

    if (!text) { toast('请输入要绘制的文字', 'error'); return; }
    if (!font) { toast('请选择字体', 'error'); return; }

    var progress = $('#textProgress');
    var btn = $('#btnTextGenerate');
    if (progress) { progress.style.display = 'block'; progress.innerHTML = '<div class="progress-ink"><div class="progress-ink__fill" style="width:0%"></div></div><p class="font-body-kai progress-text">AI 处理中…</p>'; }
    if (btn) btn.disabled = true;

    try {
        var resp = await fetch('/api/text/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: text, font: font, params: { machine_width: machineW, machine_height: machineH, feedrate: feedrate, safe_z: 5, work_z: 0, plunge_rate: 1000 } }),
        });
        var data = await resp.json();
        if (!data.success) { toast(data.message || '启动失败', 'error'); if(btn) btn.disabled = false; if(progress) progress.style.display = 'none'; return; }
        clearInterval(_textPollTimer);
        _textPollTimer = setInterval(async function() {
            try {
                var sr = await fetch('/api/text/status');
                var sd = await sr.json();
                if (!sd.running && sd.result) { clearInterval(_textPollTimer); handleTextResult(sd.result); }
            } catch(e) {}
        }, 2000);
    } catch(e) {
        toast('提交失败: ' + e.message, 'error');
        if (progress) progress.style.display = 'none';
        if (btn) btn.disabled = false;
    }
}

function handleTextResult(data) {
    var progress = $('#textProgress');
    var btn = $('#btnTextGenerate');
    if (data.success) {
        updateGCodeDisplay(data.gcode || '');
        if (data.preview_image) showPreview(data.preview_image, 'textPreview');
        toast(data.message || 'G-code 生成成功', 'success');
    } else {
        toast(data.message || '生成失败', 'error');
    }
    if (progress) progress.style.display = 'none';
    if (btn) btn.disabled = false;
}

// ═══════════════════════════════════════════════════════
//  Tab 5: 诗词 — 名篇浏览 + 一键书写
// ═══════════════════════════════════════════════════════
var poemState = {
    poems: [],
    selectedId: -1,
    page: 1,
    pageSize: 20,
    total: 0,
    fontList: [],
    searchTimer: null,
};

async function poemLoadFonts() {
    if (poemState.fontList.length > 0) return;
    try {
        var resp = await fetch('/api/text/fonts');
        var data = await resp.json();
        if (data.success && data.fonts) {
            poemState.fontList = data.fonts;
            var select = $('#poemFont');
            if (select) {
                select.innerHTML = '<option value="">-- 选择字体 --</option>';
                data.fonts.forEach(function(f) {
                    var opt = document.createElement('option');
                    opt.value = f.filename;
                    opt.textContent = f.name;
                    select.appendChild(opt);
                });
                if (data.fonts.length > 0) select.value = data.fonts[0].filename;
            }
        }
    } catch(e) { console.error('加载字体失败:', e); }
}

function poemFontChanged() {
    if (poemState.selectedId >= 0) {
        poemPreview();
    }
}

async function poemLoadList() {
    var category = ($('#poemCategory') || {}).value || '';
    var search = ($('#poemSearch') || {}).value || '';
    var params = new URLSearchParams();
    params.set('page', poemState.page);
    params.set('page_size', poemState.pageSize);
    if (category) params.set('category', category);
    if (search) params.set('search', search);

    try {
        var resp = await fetch('/api/poems/list?' + params.toString());
        var data = await resp.json();
        if (data.success) {
            poemState.poems = data.poems;
            poemState.total = data.total;
            poemRenderList();

            // 填充分类下拉
            if (data.categories) {
                var catSelect = $('#poemCategory');
                if (catSelect && catSelect.options.length <= 1) {
                    data.categories.forEach(function(c) {
                        var opt = document.createElement('option');
                        opt.value = c;
                        opt.textContent = c;
                        catSelect.appendChild(opt);
                    });
                }
            }
        }
    } catch(e) { console.error('加载诗词列表失败:', e); }
}

function poemRenderList() {
    var wrap = $('#poemListWrap');
    if (!wrap) return;

    var html = '';
    poemState.poems.forEach(function(p) {
        var selected = p.id === poemState.selectedId ? ' poem-item--selected' : '';
        html += '<div class="poem-item' + selected + '" onclick="poemSelect(' + p.id + ')" data-id="' + p.id + '">';
        html += '<div class="poem-item__title font-calligraphy-xing">' + escapeHtml(p.title) + '</div>';
        html += '<div class="poem-item__meta font-body-kai">' + escapeHtml(p.dynasty) + ' · ' + escapeHtml(p.author) + ' <span class="poem-badge">' + escapeHtml(p.category) + '</span></div>';
        html += '<div class="poem-item__line font-body-kai">' + escapeHtml(p.first_line) + '</div>';
        html += '</div>';
    });
    wrap.innerHTML = html || '<div class="font-body-kai empty-text" style="padding:20px;text-align:center;">无匹配诗词</div>';

    // 更新分页
    var totalPages = Math.ceil(poemState.total / poemState.pageSize);
    $('#poemPageInfo').textContent = '第' + poemState.page + '/' + totalPages + '页（共' + poemState.total + '首）';
    $('#poemPrevBtn').disabled = poemState.page <= 1;
    $('#poemNextBtn').disabled = poemState.page >= totalPages;

    // 更新按钮状态
    updatePoemButtons();
}

function poemSelect(id) {
    poemState.selectedId = id;
    poemRenderList();
    updatePoemButtons();
}

function poemPage(dir) {
    poemState.page += dir;
    if (poemState.page < 1) poemState.page = 1;
    poemLoadList();
}

function poemSearchDebounce() {
    clearTimeout(poemState.searchTimer);
    poemState.searchTimer = setTimeout(function() {
        poemState.page = 1;
        poemLoadList();
    }, 400);
}

function updatePoemButtons() {
    var hasSelection = poemState.selectedId >= 0;
    var hasFont = !!($('#poemFont') || {}).value;
    $('#btnPoemPreview').disabled = !hasSelection || !hasFont;
    $('#btnPoemGenerate').disabled = !hasSelection || !hasFont;
}

async function poemPreview() {
    if (poemState.selectedId < 0) { toast('请先选择一句名言', 'error'); return; }
    var font = ($('#poemFont') || {}).value || '';
    if (!font) { toast('请选择字体', 'error'); return; }

    var container = $('#poemCenter');
    if (container) {
        container.innerHTML = '<div style="text-align:center;padding:40px;"><span class="font-body-kai">渲染预览中…</span></div>';
        container.className = '';
    }

    try {
        var url = '/api/poems/' + poemState.selectedId + '/preview?font=' + encodeURIComponent(font) + '&size=500&t=' + Date.now();
        var resp = await fetch(url);
        if (!resp.ok) {
            var errText = await resp.text();
            console.error('[poemPreview] HTTP ' + resp.status + ': ' + errText);
            if (container) container.innerHTML = '<div class="center-empty"><p class="font-body-kai">预览失败 (HTTP ' + resp.status + ')</p></div>';
            return;
        }
        var data = await resp.json();
        if (!data.success || !data.image) {
            console.error('[poemPreview] API返回失败:', data);
            if (container) container.innerHTML = '<div class="center-empty"><p class="font-body-kai">预览失败: ' + (data.message || '未知错误') + '</p></div>';
            return;
        }
        // 构造 data URI 给 img 标签
        var img = new Image();
        img.onload = function() {
            if (container) {
                container.innerHTML = '';
                container.appendChild(img);
                container.className = '';
                img.style.maxWidth = '95%';
                img.style.maxHeight = '80vh';
                img.style.objectFit = 'contain';
                img.style.borderRadius = '4px';
                img.style.boxShadow = '0 4px 24px rgba(0,0,0,0.12)';
            }
        };
        img.onerror = function() {
            console.error('[poemPreview] img.onerror — base64解码失败');
            if (container) container.innerHTML = '<div class="center-empty"><p class="font-body-kai">图片解码失败</p></div>';
        };
        img.src = 'data:image/png;base64,' + data.image;
    } catch(e) {
        console.error('[poemPreview] 请求异常:', e);
        if (container) container.innerHTML = '<div class="center-empty"><p class="font-body-kai">网络错误: ' + e.message + '</p></div>';
    }
}

// 诗词/文字异步生成（WebSocket 推送结果）
var _poemPollTimer = null;
var _textPollTimer = null;

async function poemGenerate() {
    if (poemState.selectedId < 0) { toast('请先选择一句名言', 'error'); return; }
    var font = ($('#poemFont') || {}).value || '';
    if (!font) { toast('请选择字体', 'error'); return; }

    var progress = $('#poemProgress');
    var btn = $('#btnPoemGenerate');
    if (progress) { progress.style.display = 'block'; progress.innerHTML = '<div class="progress-ink"><div class="progress-ink__fill" style="width:0%"></div></div><p class="font-body-kai progress-text">AI 处理中…</p>'; }
    if (btn) btn.disabled = true;

    try {
        var resp = await fetch('/api/poems/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ poem_id: poemState.selectedId, font: font, params: {} }),
        });
        var data = await resp.json();
        if (!data.success) { toast(data.message || '启动失败', 'error'); if(btn) btn.disabled = false; if(progress) progress.style.display = 'none'; return; }
        // 异步模式：WebSocket 或轮询会推送结果
        clearInterval(_poemPollTimer);
        _poemPollTimer = setInterval(async function() {
            try {
                var sr = await fetch('/api/poems/status');
                var sd = await sr.json();
                if (!sd.running && sd.result) {
                    clearInterval(_poemPollTimer);
                    handlePoemResult(sd.result);
                }
            } catch(e) {}
        }, 2000);
    } catch(e) {
        toast('提交失败: ' + e.message, 'error');
        if (progress) progress.style.display = 'none';
        if (btn) btn.disabled = false;
    }
}

function handlePoemResult(data) {
    var progress = $('#poemProgress');
    var btn = $('#btnPoemGenerate');
    if (data.success) {
        updateGCodeDisplay(data.gcode || '');
        if (data.preview_image) showPreview(data.preview_image, 'poemCenter');
        toast(data.message || 'G-code 生成成功', 'success');
        if (STATE.robotConnected) toast('机械臂已连接，可在右侧面板点击"执行"', 'info');
    } else {
        toast(data.message || '生成失败', 'error');
    }
    if (progress) progress.style.display = 'none';
    if (btn) btn.disabled = false;
}

function escapeHtml(str) {
    var div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

// ═══════════════════════════════════════════════════════
//  摄像头控制
// ═══════════════════════════════════════════════════════
var cameraActive = false;

function cameraToggle() {
    var streamImg = $('#cameraStream');
    var localVideo = $('#localCamera');
    var offDiv = $('#cameraOff');
    var btnToggle = $('#btnCameraToggle');
    var btnCapture = $('#btnCameraCapture');

    if (cameraActive) {
        // 关闭摄像头
        stopAllCameras();
        if (streamImg) { streamImg.src = ''; streamImg.style.display = 'none'; }
        if (localVideo) { localVideo.style.display = 'none'; }
        if (offDiv) offDiv.style.display = 'block';
        if (btnToggle) btnToggle.textContent = '打开摄像头';
        if (btnCapture) btnCapture.style.display = 'none';
        var srcToggle = $('#cameraSourceToggle');
        if (srcToggle) srcToggle.style.display = 'none';
        cameraActive = false;
    } else {
        // 打开摄像头
        if (offDiv) offDiv.style.display = 'none';
        if (btnToggle) btnToggle.textContent = '关闭摄像头';
        if (btnCapture) btnCapture.style.display = 'inline-flex';
        var srcToggle2 = $('#cameraSourceToggle');
        if (srcToggle2) srcToggle2.style.display = 'inline';
        cameraActive = true;

        // 根据当前选择启动对应摄像头
        if (STATE.cameraSource === 'local') {
            startLocalCamera();
        } else {
            if (streamImg) {
                streamImg.src = '/api/camera/stream?' + Date.now();
                streamImg.style.display = 'block';
            }
        }
    }
    updateCameraUI();
}

function stopAllCameras() {
    // 停止本地摄像头
    if (STATE.localStream) {
        STATE.localStream.getTracks().forEach(function(t) { t.stop(); });
        STATE.localStream = null;
    }
    var localVideo = $('#localCamera');
    if (localVideo) { localVideo.srcObject = null; localVideo.style.display = 'none'; }
}

async function startLocalCamera() {
    var localVideo = $('#localCamera');
    var streamImg = $('#cameraStream');
    if (!localVideo) return;

    try {
        STATE.localStream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
            audio: false
        });
        localVideo.srcObject = STATE.localStream;
        localVideo.style.display = 'block';
        if (streamImg) streamImg.style.display = 'none';
    } catch(e) {
        toast('本地摄像头不可用: ' + e.message, 'error');
        // 回退到服务器摄像头
        cameraSourceSwitch('server');
        if (streamImg) {
            streamImg.src = '/api/camera/stream?' + Date.now();
            streamImg.style.display = 'block';
        }
    }
}

function cameraSourceSwitch(src) {
    STATE.cameraSource = src;
    // 更新按钮激活样式
    $$('.camera-src-btn').forEach(function(b) {
        b.classList.toggle('active', b.dataset.src === src);
    });

    if (!cameraActive) return;

    var streamImg = $('#cameraStream');
    var localVideo = $('#localCamera');

    stopAllCameras();

    if (src === 'local') {
        startLocalCamera();
    } else {
        if (localVideo) localVideo.style.display = 'none';
        if (streamImg) {
            streamImg.src = '/api/camera/stream?' + Date.now();
            streamImg.style.display = 'block';
        }
    }
}

async function cameraCapture() {
    if (STATE.cameraSource === 'local' && STATE.localStream && STATE.localStream.active) {
        // 从本地摄像头抓帧
        var localVideo = $('#localCamera');
        var canvas = $('#localCameraCanvas');
        if (!localVideo || !canvas) return;
        canvas.width = localVideo.videoWidth || 640;
        canvas.height = localVideo.videoHeight || 480;
        var ctx = canvas.getContext('2d');
        ctx.drawImage(localVideo, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(async function(blob) {
            if (blob) {
                var file = new File([blob], 'camera_capture.png', { type: 'image/png' });
                await faceUpload(file);
                toast('拍照成功，正在处理…', 'success');
            }
        }, 'image/png');
    } else {
        // 服务器摄像头拍照
        try {
            var resp = await fetch('/api/camera/capture', { method: 'POST' });
            var data = await resp.json();
            if (data.success && data.image) {
                var byteStr = atob(data.image);
                var byteArr = new Uint8Array(byteStr.length);
                for (var i = 0; i < byteStr.length; i++) byteArr[i] = byteStr.charCodeAt(i);
                var blob = new Blob([byteArr], { type: 'image/png' });
                var file = new File([blob], 'camera_capture.png', { type: 'image/png' });
                await faceUpload(file);
                toast('拍照成功，正在处理…', 'success');
            } else {
                toast('拍照失败: ' + (data.message || '摄像头无信号'), 'error');
            }
        } catch(e) {
            toast('拍照出错: ' + e.message, 'error');
        }
    }
}

function updateCameraUI() {
    var dot = $('#cameraDot');
    var label = $('#cameraLabel');
    if (dot) dot.className = 'status-dot ' + (cameraActive ? 'online' : 'offline');
    if (label) label.textContent = cameraActive ? (STATE.cameraSource === 'local' ? '本地摄像' : '摄像中') : '摄像头';
}

// ═══════════════════════════════════════════════════════
//  上传拖拽
// ═══════════════════════════════════════════════════════
function initUploadZones() {
    setupUploadZone('faceUploadZone', 'faceFileInput', faceUpload);
    setupUploadZone('calliUploadZone', 'calliFileInput', calliUpload);
}

function setupUploadZone(zoneId, inputId, handler) {
    var zone = $('#' + zoneId);
    var input = $('#' + inputId);
    if (!zone || !input) return;

    zone.addEventListener('click', function() { input.click(); });
    zone.addEventListener('dragover', function(e) { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', function() { zone.classList.remove('dragover'); });
    zone.addEventListener('drop', function(e) {
        e.preventDefault();
        zone.classList.remove('dragover');
        var file = e.dataTransfer.files[0];
        if (file) handler(file);
    });
    input.addEventListener('change', function(e) {
        var file = e.target.files[0];
        if (file) handler(file);
    });
}

// ═══════════════════════════════════════════════════════
//  初始化
// ═══════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', function() {
    initTabs();
    initUploadZones();
    initWebSocket();
    refreshPorts();
    updateRobotUI();
    updateStreamBtn();

    // 文字绘：加载字体列表
    loadFontList();

    // 文字绘：输入文字时实时预览
    var textInput = $('#textInput');
    if (textInput) {
        var previewTimer = null;
        textInput.addEventListener('input', function() {
            clearTimeout(previewTimer);
            previewTimer = setTimeout(updateTextLivePreview, 500);
        });
    }

    // 诗词：加载字体列表和诗词列表
    poemLoadFonts();
    poemLoadList();

    setInterval(refreshPorts, 5000);
    setInterval(checkCalliStatus, 3000);

    console.log('[水墨意境] 前端初始化完成');
});
