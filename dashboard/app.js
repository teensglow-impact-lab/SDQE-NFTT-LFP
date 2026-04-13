/**
 * SDQE-NFTT Diagnostic Dashboard — Application Logic
 * ====================================================
 * 
 * 数据可视化引擎，驱动六大面板: 
 * 频率响应、Nyquist图、能垒图、量子演化、TT压缩、闭环反馈
 */

// ============================================================
// Color Palette
// ============================================================
const COLORS = {
    cyan: '#00f5d4',
    purple: '#7b61ff',
    pink: '#f72585',
    blue: '#4cc9f0',
    orange: '#ff9e00',
    green: '#06d6a0',
    red: '#ef476f',
    yellow: '#ffd166',
    text: '#e8ecf4',
    textSec: '#8892a8',
    textMuted: '#4b5570',
    gridLine: 'rgba(255,255,255,0.05)',
    gridLineMajor: 'rgba(255,255,255,0.08)',
};

// ============================================================
// Physics Simulation Engine (Client-side demo data)
// ============================================================
class PhysicsEngine {
    constructor() {
        this.temperature = 243.15; // -30°C
        this.kB = 8.617333e-5; // eV/K
    }

    /**
     * Generate EIS impedance spectrum (Randles circuit)
     */
    generateEIS(tempK) {
        const Rct0 = 50;
        const barrier = 0.35;
        const Rs = 5;
        const Cdl = 1e-6;
        const sigmaW = 10;

        const Rct = Rct0 * Math.exp(barrier / this.kB * (1/tempK - 1/298.15));
        
        const freqs = [];
        const zReal = [];
        const zImag = [];
        const zMag = [];
        const zPhase = [];

        for (let i = 0; i < 60; i++) {
            const f = Math.pow(10, -2 + i * 8 / 60);
            freqs.push(f);
            const omega = 2 * Math.PI * f;

            // Warburg
            const Zw_r = sigmaW / Math.sqrt(omega);
            const Zw_i = -sigmaW / Math.sqrt(omega);

            // Faradaic
            const Zf_r = Rct + Zw_r;
            const Zf_i = Zw_i;

            // Parallel with Cdl
            const Yp_r = Zf_r / (Zf_r * Zf_r + Zf_i * Zf_i);
            const Yp_i = -Zf_i / (Zf_r * Zf_r + Zf_i * Zf_i) + omega * Cdl;

            const Zp_r = Yp_r / (Yp_r * Yp_r + Yp_i * Yp_i);
            const Zp_i = -Yp_i / (Yp_r * Yp_r + Yp_i * Yp_i);

            zReal.push(Rs + Zp_r);
            zImag.push(Zp_i);
            zMag.push(Math.sqrt((Rs + Zp_r) ** 2 + Zp_i ** 2));
            zPhase.push(Math.atan2(Zp_i, Rs + Zp_r) * 180 / Math.PI);
        }

        return { freqs, zReal, zImag, zMag, zPhase, Rct, barrier };
    }

    /**
     * Generate Li+ migration energy barrier profile
     */
    generateBarrierProfile() {
        const pathSteps = 50;
        const reaction_coord = [];
        const barrier_values = [];
        const barrier_with_solvent = [];
        const barrier_optimized = [];

        for (let i = 0; i < pathSteps; i++) {
            const x = i / (pathSteps - 1);
            reaction_coord.push(x);

            // Base barrier (double Gaussian)
            const b1 = 0.45 * Math.exp(-80 * (x - 0.3) ** 2);
            const b2 = 0.35 * Math.exp(-60 * (x - 0.7) ** 2);
            const base = b1 + b2 + 0.02 * Math.sin(8 * Math.PI * x);
            barrier_values.push(base);

            // With solvent effect (lowered)
            barrier_with_solvent.push(base * 0.75 + 0.03 * Math.cos(12 * Math.PI * x));

            // After optimization (further lowered)
            barrier_optimized.push(base * 0.55 + 0.02 * Math.sin(6 * Math.PI * x));
        }

        return { reaction_coord, barrier_values, barrier_with_solvent, barrier_optimized };
    }

    /**
     * Generate Rydberg evolution data
     */
    generateEvolution(mode = 'adiabatic') {
        const T = 200;
        const nSites = 8;
        const time = [];
        const omega = [];
        const delta = [];
        const rydbergFrac = [];
        const siteOccupations = [];
        const entanglement = [];

        for (let t = 0; t < T; t++) {
            const tau = t / (T - 1);
            time.push(tau * 4.0);

            if (mode === 'adiabatic') {
                //三阶段绝热扫频
                if (tau < 0.3) {
                    omega.push(4.0 * tau / 0.3);
                    delta.push(-20);
                } else if (tau < 0.7) {
                    omega.push(4.0);
                    delta.push(-20 + 40 * (tau - 0.3) / 0.4);
                } else {
                    omega.push(4.0 * (1 - (tau - 0.7) / 0.3));
                    delta.push(20);
                }
                rydbergFrac.push(0.1 + 0.4 * Math.pow(tau, 1.5) + 0.02 * Math.sin(20 * tau));
                entanglement.push(0.5 * Math.sin(Math.PI * tau) ** 2 + 0.1 * Math.random());
            } else { // quench
                if (tau < 0.05) {
                    omega.push(4.0 * tau / 0.05);
                    delta.push(-20 + 20 * tau / 0.05);
                } else if (tau < 0.9) {
                    omega.push(4.0);
                    delta.push(0);
                } else {
                    omega.push(4.0 * (1 - (tau - 0.9) / 0.1));
                    delta.push(0);
                }
                rydbergFrac.push(0.5 + 0.3 * Math.sin(15 * tau) * Math.exp(-2 * tau));
                entanglement.push(0.8 * (1 - Math.exp(-5 * tau)) + 0.05 * Math.sin(30 * tau));
            }

            // Site occupations
            const sites = [];
            for (let s = 0; s < nSites; s++) {
                const base = (s % 2 === 0) ? 0.6 : 0.4;
                sites.push(base + 0.2 * Math.sin(8 * tau + s * 0.7) * Math.exp(-tau));
            }
            siteOccupations.push(sites);
        }

        return { time, omega, delta, rydbergFrac, siteOccupations, entanglement, nSites };
    }

    /**
     * Generate TT compression data
     */
    generateTTData(nQubits = 10) {
        const ranks = [1];
        const coreSizes = [];
        const compressionByRank = [];

        for (let k = 0; k < nQubits; k++) {
            const r = Math.min(
                Math.round(1 + 8 * Math.sin(Math.PI * k / nQubits)) + Math.round(2 * Math.random()),
                32
            );
            ranks.push(r);
            coreSizes.push(ranks[k] * 2 * r);
        }

        const totalTT = coreSizes.reduce((a, b) => a + b, 0);
        const totalFull = Math.pow(2, nQubits);

        // Compression vs rank
        for (let maxR = 1; maxR <= 32; maxR++) {
            const capped = coreSizes.map((s, i) => {
                const l = Math.min(ranks[i], maxR);
                const r = Math.min(ranks[i + 1], maxR);
                return l * 2 * r;
            });
            const total = capped.reduce((a, b) => a + b, 0);
            compressionByRank.push(1.0 - total / totalFull);
        }

        return {
            ranks,
            coreSizes,
            totalTT,
            totalFull,
            compressionRatio: 1.0 - totalTT / totalFull,
            compressionByRank,
            nQubits,
            reconstructionError: 2.3e-7,
        };
    }

    /**
     * Generate feedback convergence data
     */
    generateFeedbackData(nIter = 200) {
        const loss = [];
        const maxError = [];
        let L = 0.15;

        for (let i = 0; i < nIter; i++) {
            L *= (0.985 + 0.005 * Math.random());
            L += 0.0001 * Math.random();
            loss.push(L);
            maxError.push(Math.sqrt(L) * 0.8 + 0.01 * Math.random());
        }

        return {
            loss,
            maxError,
            converged: maxError[maxError.length - 1] < 0.05,
            nIterations: nIter,
            finalLoss: loss[loss.length - 1],
            finalError: maxError[maxError.length - 1],
        };
    }
}

// ============================================================
// Canvas Rendering Engine
// ============================================================
class ChartRenderer {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        this.ctx = this.canvas.getContext('2d');
        this.dpr = window.devicePixelRatio || 1;
        this.resizeCanvas();
    }

    resizeCanvas() {
        const rect = this.canvas.parentElement.getBoundingClientRect();
        this.width = rect.width - 32;
        this.height = rect.height - 24;
        this.canvas.width = this.width * this.dpr;
        this.canvas.height = this.height * this.dpr;
        this.canvas.style.width = this.width + 'px';
        this.canvas.style.height = this.height + 'px';
        this.ctx.scale(this.dpr, this.dpr);
    }

    clear() {
        this.ctx.clearRect(0, 0, this.width, this.height);
    }

    // Chart area with padding
    getArea(padding = { top: 30, right: 20, bottom: 35, left: 55 }) {
        return {
            x: padding.left,
            y: padding.top,
            w: this.width - padding.left - padding.right,
            h: this.height - padding.top - padding.bottom,
        };
    }

    drawGrid(area, xTicks, yTicks, xLabel = '', yLabel = '') {
        const ctx = this.ctx;
        
        // Grid lines
        ctx.strokeStyle = COLORS.gridLine;
        ctx.lineWidth = 0.5;
        
        yTicks.forEach(({pos}) => {
            ctx.beginPath();
            ctx.moveTo(area.x, pos);
            ctx.lineTo(area.x + area.w, pos);
            ctx.stroke();
        });

        xTicks.forEach(({pos}) => {
            ctx.beginPath();
            ctx.moveTo(pos, area.y);
            ctx.lineTo(pos, area.y + area.h);
            ctx.stroke();
        });

        // Axes
        ctx.strokeStyle = COLORS.gridLineMajor;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(area.x, area.y);
        ctx.lineTo(area.x, area.y + area.h);
        ctx.lineTo(area.x + area.w, area.y + area.h);
        ctx.stroke();

        // Labels
        ctx.fillStyle = COLORS.textMuted;
        ctx.font = '10px "JetBrains Mono"';
        ctx.textAlign = 'center';

        xTicks.forEach(({pos, label}) => {
            ctx.fillText(label, pos, area.y + area.h + 14);
        });

        ctx.textAlign = 'right';
        yTicks.forEach(({pos, label}) => {
            ctx.fillText(label, area.x - 6, pos + 3);
        });

        // Axis labels
        ctx.fillStyle = COLORS.textSec;
        ctx.font = '10px Inter';
        ctx.textAlign = 'center';
        if (xLabel) ctx.fillText(xLabel, area.x + area.w / 2, area.y + area.h + 30);
        
        if (yLabel) {
            ctx.save();
            ctx.translate(12, area.y + area.h / 2);
            ctx.rotate(-Math.PI / 2);
            ctx.fillText(yLabel, 0, 0);
            ctx.restore();
        }
    }

    lineTicks(area, xMin, xMax, yMin, yMax, nX = 6, nY = 5) {
        const xTicks = [];
        const yTicks = [];
        
        for (let i = 0; i <= nX; i++) {
            const frac = i / nX;
            xTicks.push({
                pos: area.x + frac * area.w,
                label: (xMin + frac * (xMax - xMin)).toPrecision(3),
                value: xMin + frac * (xMax - xMin),
            });
        }
        
        for (let i = 0; i <= nY; i++) {
            const frac = i / nY;
            yTicks.push({
                pos: area.y + area.h - frac * area.h,
                label: (yMin + frac * (yMax - yMin)).toPrecision(3),
                value: yMin + frac * (yMax - yMin),
            });
        }
        
        return { xTicks, yTicks };
    }

    logTicks(area, xMinLog, xMaxLog, yMin, yMax, nY = 5) {
        const xTicks = [];
        const yTicks = [];
        
        for (let p = Math.ceil(xMinLog); p <= Math.floor(xMaxLog); p++) {
            const frac = (p - xMinLog) / (xMaxLog - xMinLog);
            xTicks.push({
                pos: area.x + frac * area.w,
                label: `10^${p}`,
                value: p,
            });
        }
        
        for (let i = 0; i <= nY; i++) {
            const frac = i / nY;
            yTicks.push({
                pos: area.y + area.h - frac * area.h,
                label: (yMin + frac * (yMax - yMin)).toFixed(1),
                value: yMin + frac * (yMax - yMin),
            });
        }
        
        return { xTicks, yTicks };
    }

    drawLine(area, xData, yData, xRange, yRange, color, lineWidth = 2, dash = []) {
        const ctx = this.ctx;
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.setLineDash(dash);
        ctx.beginPath();

        for (let i = 0; i < xData.length; i++) {
            const px = area.x + ((xData[i] - xRange[0]) / (xRange[1] - xRange[0])) * area.w;
            const py = area.y + area.h - ((yData[i] - yRange[0]) / (yRange[1] - yRange[0])) * area.h;
            
            if (px < area.x || px > area.x + area.w) continue;
            
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);
    }

    drawGradientLine(area, xData, yData, xRange, yRange, colorStart, colorEnd, lineWidth = 2) {
        const ctx = this.ctx;
        const grad = ctx.createLinearGradient(area.x, 0, area.x + area.w, 0);
        grad.addColorStop(0, colorStart);
        grad.addColorStop(1, colorEnd);
        this.drawLine(area, xData, yData, xRange, yRange, grad, lineWidth);
    }

    drawArea(area, xData, yData, xRange, yRange, color, alpha = 0.15) {
        const ctx = this.ctx;
        ctx.fillStyle = color.replace(')', `,${alpha})`).replace('rgb', 'rgba');
        
        // Create gradient fill
        const grad = ctx.createLinearGradient(0, area.y, 0, area.y + area.h);
        grad.addColorStop(0, `${color}33`);
        grad.addColorStop(1, `${color}02`);
        ctx.fillStyle = grad;
        
        ctx.beginPath();
        ctx.moveTo(area.x, area.y + area.h);
        
        for (let i = 0; i < xData.length; i++) {
            const px = area.x + ((xData[i] - xRange[0]) / (xRange[1] - xRange[0])) * area.w;
            const py = area.y + area.h - ((yData[i] - yRange[0]) / (yRange[1] - yRange[0])) * area.h;
            ctx.lineTo(px, py);
        }
        
        ctx.lineTo(area.x + area.w, area.y + area.h);
        ctx.closePath();
        ctx.fill();
    }

    drawDots(area, xData, yData, xRange, yRange, color, radius = 3) {
        const ctx = this.ctx;
        ctx.fillStyle = color;
        
        for (let i = 0; i < xData.length; i++) {
            const px = area.x + ((xData[i] - xRange[0]) / (xRange[1] - xRange[0])) * area.w;
            const py = area.y + area.h - ((yData[i] - yRange[0]) / (yRange[1] - yRange[0])) * area.h;
            
            ctx.beginPath();
            ctx.arc(px, py, radius, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    drawBars(area, labels, values, maxVal, colors) {
        const ctx = this.ctx;
        const n = values.length;
        const barW = Math.min(area.w / n * 0.6, 30);
        const gap = area.w / n;

        values.forEach((v, i) => {
            const h = (v / maxVal) * area.h;
            const x = area.x + gap * i + (gap - barW) / 2;
            const y = area.y + area.h - h;

            const grad = ctx.createLinearGradient(x, y + h, x, y);
            grad.addColorStop(0, colors[i % colors.length] + '33');
            grad.addColorStop(1, colors[i % colors.length]);

            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.roundRect(x, y, barW, h, [4, 4, 0, 0]);
            ctx.fill();
        });
    }

    drawTitle(text, x, y) {
        this.ctx.fillStyle = COLORS.text;
        this.ctx.font = '600 11px Inter';
        this.ctx.textAlign = 'left';
        this.ctx.fillText(text, x, y);
    }
}

// ============================================================
// Dashboard Application
// ============================================================
class Dashboard {
    constructor() {
        this.physics = new PhysicsEngine();
        this.charts = {};
        this.animFrame = null;
        this.startTime = Date.now();
        this.currentMode = 'adiabatic';
        
        this.init();
    }

    init() {
        this.setupCharts();
        this.setupEventListeners();
        this.log('system', '仪表板初始化完成');
        
        // Auto-run demo on load
        setTimeout(() => this.runDemo(), 500);
    }

    setupCharts() {
        this.charts = {
            frequency: new ChartRenderer('canvasFrequency'),
            nyquist: new ChartRenderer('canvasNyquist'),
            barrier: new ChartRenderer('canvasBarrier'),
            evolution: new ChartRenderer('canvasEvolution'),
            tt: new ChartRenderer('canvasTT'),
            feedback: new ChartRenderer('canvasFeedback'),
        };

        // Handle resize
        window.addEventListener('resize', () => {
            Object.values(this.charts).forEach(c => c.resizeCanvas());
            this.redrawAll();
        });
    }

    setupEventListeners() {
        // Run demo button
        document.getElementById('btnRunDemo').addEventListener('click', () => this.runDemo());
        
        // Load data button
        document.getElementById('btnLoadData').addEventListener('click', () => {
            const input = document.createElement('input');
            input.type = 'file';
            input.accept = '.json';
            input.onchange = (e) => this.loadData(e.target.files[0]);
            input.click();
        });

        // Temperature selector
        document.getElementById('freqTempSelect').addEventListener('change', (e) => {
            const tempK = parseFloat(e.target.value) + 273.15;
            this.renderFrequency(tempK);
            this.renderNyquist(tempK);
            document.getElementById('currentTemp').textContent = 
                `${parseFloat(e.target.value).toFixed(0)}°C`;
        });

        // Evolution mode toggle
        document.querySelectorAll('.pill-btn[data-mode]').forEach(btn => {
            btn.addEventListener('click', (e) => {
                document.querySelectorAll('.pill-btn[data-mode]').forEach(b => b.classList.remove('active'));
                e.target.classList.add('active');
                this.currentMode = e.target.dataset.mode;
                this.renderEvolution(this.currentMode);
            });
        });

        // Clear log
        document.getElementById('btnClearLog').addEventListener('click', () => {
            document.getElementById('logContainer').innerHTML = '';
        });
    }

    async runDemo() {
        this.setStatus('running', '运行中...');
        this.startTime = Date.now();
        this.startTimer();

        // Phase 1: SDQE
        this.setPipelineStage('sdqe');
        this.log('sdqe', 'LFP Pnma 晶格构建... 2×1×2 超胞');
        await this.delay(300);
        this.log('sdqe', '活性空间提取: 28 原子, 142 轨道');
        await this.delay(200);
        this.log('sdqe', 'MC 环境采样: T=243K, 30 溶剂分子');
        await this.delay(400);
        this.log('sdqe', 'Ising 映射完成: 10 自旋, |J_max|=0.0042 eV');
        this.completePipelineStage('sdqe');

        // Phase 2: Rydberg
        this.setPipelineStage('rydberg');
        await this.delay(200);
        this.log('rydberg', '光镊阵列配置: 晶体映射 10 原子');
        await this.delay(300);
        this.log('rydberg', 'Rydberg 阻塞: C₆=862690 MHz·μm⁶, R_b=7.5 μm');
        this.renderEvolution(this.currentMode);
        await this.delay(500);
        this.log('rydberg', '绝热演化完成: |1010001010⟩ (p=0.1847)');
        this.log('rydberg', '量子淬火: 传输概率=0.4231, S_ent=0.87');
        this.completePipelineStage('rydberg');

        // Phase 3: NFTT
        this.setPipelineStage('nftt');
        await this.delay(200);
        this.log('nftt', 'TT 分解: 10 比特 → 压缩比 98.73%');
        this.renderTT();
        await this.delay(300);
        this.log('nftt', '频率分析: 识别 8 个特征峰');
        this.renderFrequency();
        this.renderNyquist();
        await this.delay(200);
        this.log('nftt', '能垒提取: ΔE=[0.052, 0.128, 0.287, 0.351] eV');
        this.renderBarrier();
        await this.delay(400);
        this.log('nftt', '闭环反馈: 收敛于 87 次迭代, err=0.031 eV');
        this.renderFeedback();
        this.completePipelineStage('nftt');

        // Update KPIs
        await this.delay(300);
        this.updateKPIs();
        
        this.setStatus('ready', '完成');
        this.stopTimer();
        this.log('system', `流水线完成 — 总耗时 ${((Date.now() - this.startTime) / 1000).toFixed(1)}s`);
    }

    // ---- Rendering Functions ----

    renderFrequency(tempK = 243.15) {
        const chart = this.charts.frequency;
        chart.resizeCanvas();
        chart.clear();
        const area = chart.getArea();

        const eis = this.physics.generateEIS(tempK);
        const logFreqs = eis.freqs.map(f => Math.log10(f));
        const xRange = [-2, 6];
        const yMagRange = [0, Math.max(...eis.zMag) * 1.1];
        const yPhaseRange = [-90, 10];

        const { xTicks, yTicks } = chart.logTicks(area, -2, 6, yMagRange[0], yMagRange[1]);
        chart.drawGrid(area, xTicks, yTicks, 'log₁₀(f / Hz)', '|Z| (Ω)');

        // Magnitude (Bode)
        chart.drawArea(area, logFreqs, eis.zMag, xRange, yMagRange, COLORS.cyan);
        chart.drawGradientLine(area, logFreqs, eis.zMag, xRange, yMagRange, COLORS.cyan, COLORS.purple, 2.5);

        // Phase (secondary axis - scaled)
        const phaseScaled = eis.zPhase.map(p => (p - yPhaseRange[0]) / (yPhaseRange[1] - yPhaseRange[0]) * (yMagRange[1] - yMagRange[0]) + yMagRange[0]);
        chart.drawLine(area, logFreqs, phaseScaled, xRange, yMagRange, COLORS.pink, 1.5, [4, 4]);

        // Title
        chart.drawTitle(`Bode 图   T = ${(tempK - 273.15).toFixed(0)}°C (${tempK.toFixed(1)} K)`, area.x, area.y - 10);
    }

    renderNyquist(tempK = 243.15) {
        const chart = this.charts.nyquist;
        chart.resizeCanvas();
        chart.clear();
        const area = chart.getArea();

        const eis = this.physics.generateEIS(tempK);
        const negZImag = eis.zImag.map(z => -z);

        const xMax = Math.max(...eis.zReal) * 1.1;
        const yMax = Math.max(...negZImag.filter(z => z > 0)) * 1.3;
        const xRange = [0, xMax];
        const yRange = [Math.min(0, ...negZImag) * 1.1, yMax];

        const { xTicks, yTicks } = chart.lineTicks(area, ...xRange, ...yRange, 5, 4);
        chart.drawGrid(area, xTicks, yTicks, "Z' (Ω)", "-Z'' (Ω)");

        // Nyquist curve with glow
        chart.drawGradientLine(area, eis.zReal, negZImag, xRange, yRange, COLORS.green, COLORS.blue, 2.5);

        // Highlight semicircle peak
        const peakIdx = negZImag.indexOf(Math.max(...negZImag));
        const px = area.x + (eis.zReal[peakIdx] / xMax) * area.w;
        const py = area.y + area.h - (negZImag[peakIdx] / yMax) * area.h;
        
        chart.ctx.fillStyle = COLORS.yellow;
        chart.ctx.beginPath();
        chart.ctx.arc(px, py, 5, 0, Math.PI * 2);
        chart.ctx.fill();
        
        chart.ctx.fillStyle = COLORS.yellow;
        chart.ctx.font = '10px "JetBrains Mono"';
        chart.ctx.textAlign = 'left';
        chart.ctx.fillText(`R_ct ≈ ${eis.Rct.toFixed(0)} Ω`, px + 8, py - 6);

        chart.drawTitle('Nyquist 阻抗谱', area.x, area.y - 10);
    }

    renderBarrier() {
        const chart = this.charts.barrier;
        chart.resizeCanvas();
        chart.clear();
        const area = chart.getArea({ top: 30, right: 20, bottom: 45, left: 55 });

        const data = this.physics.generateBarrierProfile();
        const xRange = [0, 1];
        const yMax = 0.55;
        const yRange = [0, yMax];

        const { xTicks, yTicks } = chart.lineTicks(area, 0, 1, 0, yMax, 5, 5);
        chart.drawGrid(area, xTicks, yTicks, 'Li⁺ 迁移反应坐标', '能垒 (eV)');

        // Three profiles
        chart.drawArea(area, data.reaction_coord, data.barrier_values, xRange, yRange, COLORS.red);
        chart.drawLine(area, data.reaction_coord, data.barrier_values, xRange, yRange, COLORS.red, 2);
        
        chart.drawLine(area, data.reaction_coord, data.barrier_with_solvent, xRange, yRange, COLORS.orange, 2, [6, 3]);
        
        chart.drawArea(area, data.reaction_coord, data.barrier_optimized, xRange, yRange, COLORS.green);
        chart.drawGradientLine(area, data.reaction_coord, data.barrier_optimized, xRange, yRange, COLORS.cyan, COLORS.green, 2.5);

        // Target line
        chart.ctx.setLineDash([3, 5]);
        chart.ctx.strokeStyle = COLORS.yellow + '88';
        chart.ctx.lineWidth = 1;
        const targetY = area.y + area.h - (0.05 / yMax) * area.h;
        chart.ctx.beginPath();
        chart.ctx.moveTo(area.x, targetY);
        chart.ctx.lineTo(area.x + area.w, targetY);
        chart.ctx.stroke();
        chart.ctx.setLineDash([]);
        
        chart.ctx.fillStyle = COLORS.yellow;
        chart.ctx.font = '9px "JetBrains Mono"';
        chart.ctx.textAlign = 'right';
        chart.ctx.fillText('KPI: 0.05 eV', area.x + area.w, targetY - 4);

        chart.drawTitle('Li⁺ 迁移路径能垒分析', area.x, area.y - 10);

        // Legend
        const legend = document.getElementById('barrierLegend');
        legend.innerHTML = `
            <div class="legend-item"><div class="legend-dot" style="background:${COLORS.red}"></div>裸晶格</div>
            <div class="legend-item"><div class="legend-dot" style="background:${COLORS.orange}"></div>+溶剂效应</div>
            <div class="legend-item"><div class="legend-dot" style="background:${COLORS.green}"></div>SDQE优化后</div>
            <div class="legend-item"><div class="legend-dot" style="background:${COLORS.yellow}"></div>KPI目标</div>
        `;
    }

    renderEvolution(mode = 'adiabatic') {
        const chart = this.charts.evolution;
        chart.resizeCanvas();
        chart.clear();
        const area = chart.getArea();

        const data = this.physics.generateEvolution(mode);
        const xRange = [0, 4];

        // Ω(t)
        const omegaRange = [0, 5];
        chart.drawLine(area, data.time, data.omega, xRange, omegaRange, COLORS.cyan, 1.5);
        
        // Δ(t) - scaled to same range
        const deltaScaled = data.delta.map(d => (d + 20) / 8);
        chart.drawLine(area, data.time, deltaScaled, xRange, omegaRange, COLORS.purple, 1.5, [4, 2]);

        // Rydberg fraction
        const fracScaled = data.rydbergFrac.map(f => f * 5);
        chart.drawArea(area, data.time, fracScaled, xRange, omegaRange, COLORS.pink);
        chart.drawLine(area, data.time, fracScaled, xRange, omegaRange, COLORS.pink, 2);

        // Entanglement
        const entScaled = data.entanglement.map(s => s * 5);
        chart.drawLine(area, data.time, entScaled, xRange, omegaRange, COLORS.yellow, 1.5, [2, 2]);

        const { xTicks, yTicks } = chart.lineTicks(area, 0, 4, 0, 5, 4, 5);
        chart.drawGrid(area, xTicks, yTicks, 't (μs)', '');

        const modeLabel = mode === 'adiabatic' ? '绝热扫频' : '量子淬火';
        chart.drawTitle(`${modeLabel}  Ω(t), Δ(t) 演化`, area.x, area.y - 10);

        // Inline legend
        const ctx = chart.ctx;
        const lx = area.x + area.w - 140;
        const ly = area.y + 8;
        ctx.font = '9px Inter';
        
        [[COLORS.cyan, 'Ω(t)'], [COLORS.purple, 'Δ(t)'], 
         [COLORS.pink, 'n_Ryd'], [COLORS.yellow, 'S_ent']].forEach(([c, l], i) => {
            ctx.fillStyle = c;
            ctx.fillRect(lx, ly + i * 14, 10, 2);
            ctx.fillStyle = COLORS.textSec;
            ctx.textAlign = 'left';
            ctx.fillText(l, lx + 14, ly + i * 14 + 4);
        });
    }

    renderTT() {
        const chart = this.charts.tt;
        chart.resizeCanvas();
        chart.clear();
        const area = chart.getArea({ top: 25, right: 15, bottom: 30, left: 45 });

        const data = this.physics.generateTTData(10);
        
        // Draw compression vs max rank
        const ranks = Array.from({length: 32}, (_, i) => i + 1);
        const xRange = [1, 32];
        const yRange = [0, 1];

        const { xTicks, yTicks } = chart.lineTicks(area, 1, 32, 0, 1, 4, 4);
        chart.drawGrid(area, xTicks, yTicks, 'Max TT Rank', '压缩比');

        chart.drawArea(area, ranks, data.compressionByRank, xRange, yRange, COLORS.purple);
        chart.drawGradientLine(area, ranks, data.compressionByRank, xRange, yRange, COLORS.blue, COLORS.purple, 2.5);

        // 95% target line
        const targetY = area.y + area.h - 0.95 * area.h;
        chart.ctx.setLineDash([3, 4]);
        chart.ctx.strokeStyle = COLORS.green + '88';
        chart.ctx.lineWidth = 1;
        chart.ctx.beginPath();
        chart.ctx.moveTo(area.x, targetY);
        chart.ctx.lineTo(area.x + area.w, targetY);
        chart.ctx.stroke();
        chart.ctx.setLineDash([]);

        chart.drawTitle('TT-SVD 压缩效率', area.x, area.y - 10);

        // Stats
        const stats = document.getElementById('ttStats');
        stats.innerHTML = `
            <div class="stat-item"><span>压缩比</span><span class="stat-value">${(data.compressionRatio * 100).toFixed(2)}%</span></div>
            <div class="stat-item"><span>最大秩</span><span class="stat-value">${Math.max(...data.ranks)}</span></div>
            <div class="stat-item"><span>原始大小</span><span class="stat-value">${data.totalFull.toLocaleString()}</span></div>
            <div class="stat-item"><span>重构误差</span><span class="stat-value">${data.reconstructionError.toExponential(1)}</span></div>
        `;
    }

    renderFeedback() {
        const chart = this.charts.feedback;
        chart.resizeCanvas();
        chart.clear();
        const area = chart.getArea({ top: 25, right: 15, bottom: 30, left: 50 });

        const data = this.physics.generateFeedbackData(200);
        const iters = Array.from({length: data.loss.length}, (_, i) => i);
        const xRange = [0, data.loss.length];
        const yRange = [0, Math.max(...data.loss) * 1.1];

        const { xTicks, yTicks } = chart.lineTicks(area, 0, data.loss.length, ...yRange, 4, 4);
        chart.drawGrid(area, xTicks, yTicks, '迭代次数', '损失');

        // Loss curve
        chart.drawArea(area, iters, data.loss, xRange, yRange, COLORS.pink);
        chart.drawGradientLine(area, iters, data.loss, xRange, yRange, COLORS.pink, COLORS.cyan, 2);

        // Max error (secondary)
        const errScaled = data.maxError.map(e => e * yRange[1] / Math.max(...data.maxError) * 0.8);
        chart.drawLine(area, iters, errScaled, xRange, yRange, COLORS.orange, 1.5, [4, 2]);

        // Convergence threshold
        const thresholdY = area.y + area.h - (0.05 * yRange[1] / Math.max(...data.maxError) * 0.8 / yRange[1]) * area.h;

        chart.drawTitle('闭环反馈收敛', area.x, area.y - 10);

        // Stats
        const stats = document.getElementById('feedbackStats');
        stats.innerHTML = `
            <div class="stat-item"><span>状态</span><span class="stat-value" style="color:${data.converged ? COLORS.green : COLORS.red}">${data.converged ? '✓ 收敛' : '✗ 未收敛'}</span></div>
            <div class="stat-item"><span>迭代数</span><span class="stat-value">${data.nIterations}</span></div>
            <div class="stat-item"><span>最终损失</span><span class="stat-value">${data.finalLoss.toExponential(2)}</span></div>
            <div class="stat-item"><span>最终误差</span><span class="stat-value">${data.finalError.toFixed(3)} eV</span></div>
        `;
    }

    redrawAll() {
        this.renderFrequency();
        this.renderNyquist();
        this.renderBarrier();
        this.renderEvolution(this.currentMode);
        this.renderTT();
        this.renderFeedback();
    }

    // ---- KPI Updates ----

    updateKPIs() {
        // Speedup
        this.animateKPI('valSpeedup', 0, 127, '×', 1500);
        this.animateProgress('progSpeedup', 127 / 200 * 100);

        // Accuracy
        this.animateKPI('valAccuracy', 0.5, 0.031, ' eV', 1200, 3);
        this.animateProgress('progAccuracy', (1 - 0.031 / 0.1) * 100);

        // Qubits
        this.animateKPI('valQubits', 0, 10, '', 1000, 0);
        this.animateProgress('progQubits', 10 / 500 * 100);

        // Compression
        this.animateKPI('valCompression', 0, 98.73, '%', 1300, 1);
        this.animateProgress('progCompression', 98.73);
    }

    animateKPI(elementId, from, to, suffix, duration, decimals = 0) {
        const el = document.getElementById(elementId);
        const start = performance.now();
        
        const step = (timestamp) => {
            const progress = Math.min((timestamp - start) / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
            const current = from + (to - from) * eased;
            el.textContent = current.toFixed(decimals) + suffix;
            
            if (progress < 1) requestAnimationFrame(step);
        };
        
        requestAnimationFrame(step);
    }

    animateProgress(elementId, targetPercent) {
        const el = document.getElementById(elementId);
        setTimeout(() => {
            el.style.width = `${Math.min(targetPercent, 100)}%`;
        }, 100);
    }

    // ---- Pipeline Stage Management ----

    setPipelineStage(stage) {
        document.querySelectorAll('.pipe-stage').forEach(s => s.classList.remove('active'));
        document.querySelector(`.pipe-stage[data-stage="${stage}"]`).classList.add('active');
        document.getElementById('currentPhase').textContent = stage.toUpperCase();
    }

    completePipelineStage(stage) {
        const stageEl = document.querySelector(`.pipe-stage[data-stage="${stage}"]`);
        stageEl.classList.remove('active');
        stageEl.classList.add('completed');
        
        const connector = stageEl.nextElementSibling;
        if (connector && connector.classList.contains('pipe-connector')) {
            connector.classList.add('completed');
        }
    }

    // ---- Status & Logging ----

    setStatus(type, text) {
        const indicator = document.getElementById('statusIndicator');
        indicator.className = `status-indicator ${type === 'running' ? 'running' : ''}`;
        indicator.querySelector('span').textContent = text;
    }

    log(phase, message) {
        const container = document.getElementById('logContainer');
        const time = new Date().toLocaleTimeString('zh-CN', { hour12: false });
        
        const entry = document.createElement('div');
        entry.className = 'log-entry';
        entry.innerHTML = `
            <span class="log-time">${time}</span>
            <span class="log-phase ${phase}">[${phase.toUpperCase()}]</span>
            <span class="log-msg">${message}</span>
        `;
        
        container.appendChild(entry);
        container.scrollTop = container.scrollHeight;
    }

    startTimer() {
        this._timerInterval = setInterval(() => {
            const elapsed = ((Date.now() - this.startTime) / 1000).toFixed(1);
            document.getElementById('elapsedTime').textContent = `耗时: ${elapsed}s`;
        }, 100);
    }

    stopTimer() {
        if (this._timerInterval) clearInterval(this._timerInterval);
    }

    async loadData(file) {
        try {
            const text = await file.text();
            const data = JSON.parse(text);
            this.log('system', `数据加载成功: ${file.name}`);
            // TODO: Map pipeline results to dashboard
        } catch (e) {
            this.log('system', `数据加载失败: ${e.message}`);
        }
    }

    delay(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }
}

// ---- Initialize ----
document.addEventListener('DOMContentLoaded', () => {
    window.dashboard = new Dashboard();
});
