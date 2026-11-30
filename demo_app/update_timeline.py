import os

index_path = 'C:/CDTTNT/demo_app/static/index.html'
with open(index_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Add CSS
css_snippet = """
    /* =========================================================================
       TIMELINE MATRIX (Slide 3 Design)
       ========================================================================= */
    .timeline-matrix-section {
      padding: 14px 20px;
      border-bottom: 1px solid var(--border);
      background: rgba(15, 23, 42, 0.55);
    }
    .timeline-sub-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
    }
    .timeline-title {
      font-size: 13px;
      font-weight: 700;
      color: #ffffff;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .timeline-forecast-from {
      font-size: 11px;
      color: var(--text-muted);
    }
    .timeline-forecast-from strong {
      color: var(--primary-light);
    }
    .timeline-scroll-wrap {
      overflow-x: auto;
      padding-bottom: 4px;
    }
    .timeline-grid {
      display: grid;
      grid-template-columns: 74px repeat(8, minmax(38px, 1fr));
      gap: 4px;
      font-size: 11px;
      text-align: center;
      min-width: 400px;
    }
    .grid-row-label {
      text-align: left;
      font-weight: 600;
      color: var(--text-dim);
      display: flex;
      align-items: center;
      padding: 4px 0;
      font-size: 11px;
    }
    .grid-hour-header {
      color: #94a3b8;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      padding: 3px 0;
    }
    .grid-risk-cell {
      padding: 5px 2px;
      border-radius: 5px;
      font-size: 9.5px;
      font-weight: 700;
      display: flex;
      align-items: center;
      justify-content: center;
      letter-spacing: -0.02em;
    }
    .cell-thap { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .cell-tb { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
    .cell-cao { background: rgba(239, 68, 68, 0.25); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.5); }
    .cell-nodata { background: rgba(100, 116, 139, 0.15); color: #94a3b8; border: 1px solid rgba(100, 116, 139, 0.25); }

    .grid-rain-cell {
      background: rgba(56, 189, 248, 0.08);
      border-radius: 4px;
      padding: 4px 2px;
      font-size: 10px;
      font-family: var(--font-mono);
      color: #38bdf8;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 2px;
    }
    .rain-bar-fill {
      width: 100%;
      max-width: 18px;
      background: #0284c7;
      border-radius: 2px;
      min-height: 2px;
    }

    .slide3-legend {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      margin-top: 10px;
      padding-top: 8px;
      border-top: 1px solid rgba(255, 255, 255, 0.06);
      font-size: 10.5px;
      color: var(--text-dim);
    }
    .slide3-leg-item {
      display: flex;
      align-items: center;
      gap: 4px;
    }
    .leg-box {
      width: 9px;
      height: 9px;
      border-radius: 2px;
    }
"""

if 'TIMELINE MATRIX (Slide 3 Design)' not in content:
    content = content.replace('/* TIMELINE CHART SECTION */', css_snippet + '\n    /* TIMELINE CHART SECTION */')

# 2. Add HTML Component right before chart-section
html_snippet = """
      <!-- =====================================================================
           TIMELINE MATRIX (Slide 3 Design: 24h Risk & Rainfall Grid)
           ===================================================================== -->
      <div class="timeline-matrix-section">
        <div class="timeline-sub-header">
          <div class="timeline-title">
            <i class="fa-solid fa-timeline"></i> Dự báo 24 giờ tới (Theo giờ)
          </div>
          <div class="timeline-forecast-from">
            Dự báo từ: <strong id="timelineForecastFrom">23:00, 11/10</strong>
          </div>
        </div>

        <div class="timeline-scroll-wrap">
          <div class="timeline-grid" id="timelineGridContainer">
            <!-- Populated dynamically: Hour header, Risk row, Rain row -->
          </div>
        </div>

        <!-- Slide 3 Legend Row -->
        <div class="slide3-legend">
          <span style="font-weight: 600; color: #94a3b8;">Chú giải:</span>
          <div class="slide3-leg-item"><span class="leg-box" style="background:#10b981;"></span> Thấp</div>
          <div class="slide3-leg-item"><span class="leg-box" style="background:#f59e0b;"></span> Trung bình</div>
          <div class="slide3-leg-item"><span class="leg-box" style="background:#ef4444;"></span> Cao</div>
          <div class="slide3-leg-item"><span class="leg-box" style="background:#64748b;"></span> Chưa đủ dữ liệu</div>
          <span style="color:#475569;">|</span>
          <div class="slide3-leg-item"><i class="fa-solid fa-water" style="color:#ef4444;"></i> Đang ngập</div>
          <div class="slide3-leg-item"><i class="fa-solid fa-history" style="color:#f59e0b;"></i> Từng ngập</div>
          <div class="slide3-leg-item"><i class="fa-solid fa-cloud-rain" style="color:#38bdf8;"></i> Mưa</div>
        </div>
      </div>
"""

target_marker = '<!-- 24h Forecast Chart (Slide 3) -->'
if target_marker in content and 'timeline-matrix-section' not in content:
    content = content.replace(target_marker, html_snippet + '\n      ' + target_marker)

# 3. Add updateTimelineGrid function in JS
js_render_snippet = """
    // Render Timeline Grid (Slide 3 exact 2-row layout)
    function renderTimelineGrid(scenario, streetData) {
      document.getElementById('timelineForecastFrom').textContent = scenario.info.timestamp;
      const container = document.getElementById('timelineGridContainer');
      container.innerHTML = '';

      // Sample 8 major timesteps across 24h (+1h, +3h, +6h, +9h, +12h, +15h, +18h, +21h, +24h) like Slide 3 (23h, 02h, 05h, 08h, 11h, 14h, 17h, 20h)
      const stepIndices = [0, 2, 5, 8, 11, 14, 17, 20]; // 8 steps
      
      // Row 1: Label + Hours
      const labelHour = document.createElement('div');
      labelHour.className = 'grid-row-label';
      labelHour.textContent = 'Thời gian';
      container.appendChild(labelHour);

      stepIndices.forEach(idx => {
        const w = scenario.weather[idx];
        const col = document.createElement('div');
        col.className = 'grid-hour-header';
        const hourStr = (w.time && w.time.split(' ')[1]) ? w.time.split(' ')[1].substring(0, 2) + 'h' : `+${idx+1}h`;
        col.textContent = hourStr;
        container.appendChild(col);
      });

      // Row 2: Label + Risk
      const labelRisk = document.createElement('div');
      labelRisk.className = 'grid-row-label';
      labelRisk.textContent = 'Nguy cơ';
      container.appendChild(labelRisk);

      stepIndices.forEach(idx => {
        const pVal = streetData.hourly_pred_cm[idx] || 0.0;
        const col = document.createElement('div');
        col.className = 'grid-risk-cell';
        if (pVal >= 25.0) {
          col.classList.add('cell-cao');
          col.textContent = 'Cao';
        } else if (pVal >= 10.0) {
          col.classList.add('cell-tb');
          col.textContent = 'Trung bình';
        } else {
          col.classList.add('cell-thap');
          col.textContent = 'Thấp';
        }
        col.title = `Dự báo ngập: ${pVal} cm`;
        container.appendChild(col);
      });

      // Row 3: Label + Rain
      const labelRain = document.createElement('div');
      labelRain.className = 'grid-row-label';
      labelRain.textContent = 'Lượng mưa';
      container.appendChild(labelRain);

      stepIndices.forEach(idx => {
        const rVal = scenario.weather[idx].rain_mm || 0.0;
        const col = document.createElement('div');
        col.className = 'grid-rain-cell';
        const heightPct = Math.min(100, Math.max(15, (rVal / 25.0) * 100));
        col.innerHTML = `
          <div class='rain-bar-fill' style='height: ${heightPct}%;'></div>
          <span>${rVal > 0 ? rVal : '0'}</span>
        `;
        col.title = `Mưa: ${rVal} mm`;
        container.appendChild(col);
      });
    }
"""

if 'function renderTimelineGrid' not in content:
    content = content.replace('function selectStreet(streetId) {', js_render_snippet + '\n    function selectStreet(streetId) {')
    content = content.replace('// Update Chart\n      renderChart(scenario, sData);', '// Update Timeline & Chart (Slide 3)\n      renderTimelineGrid(scenario, sData);\n      renderChart(scenario, sData);')

with open(index_path, 'w', encoding='utf-8') as f:
    f.write(content)

# Update standalone html file as well
standalone_path = 'C:/CDTTNT/hanoi_flood_watch_demo.html'
data_json = open('C:/CDTTNT/demo_app/data/demo_data.json', encoding='utf-8').read()
embedded_script = f'<script>window.EMBEDDED_DEMO_DATA = {data_json};</script>'
html_standalone = content.replace('<script>', embedded_script + '\n  <script>')
html_standalone = html_standalone.replace("const res = await fetch('/api/data');\n        APP_DATA = await res.json();", 'APP_DATA = window.EMBEDDED_DEMO_DATA;')

with open(standalone_path, 'w', encoding='utf-8') as f:
    f.write(html_standalone)

print('Updated index.html and standalone demo file successfully!')
