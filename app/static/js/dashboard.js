(function () {
  "use strict";

  const HMI = (window.HMI = window.HMI || {});
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderBars(containerId, countsObj, total, colorMap) {
    const container = $(containerId);
    if (!container) return;
    const entries = Object.entries(countsObj || {});
    if (entries.length === 0) {
      container.innerHTML = '<div style="color:var(--text-muted); font-size:12px;">No records available.</div>';
      return;
    }
    const maxVal = Math.max(1, total || 1, ...entries.map(([, v]) => v));
    container.innerHTML = entries
      .map(([label, count]) => {
        const pct = Math.round((count / maxVal) * 100);
        const fillClass = (colorMap && colorMap[label]) || "";
        return `<div class="bar-row">
          <div class="bar-label" title="${escapeHtml(label)}">${escapeHtml(label)}</div>
          <div class="bar-track"><div class="bar-fill ${fillClass}" style="width:${pct}%"></div></div>
          <div class="bar-count">${count}</div>
        </div>`;
      })
      .join("");
  }

  function buildFilterQuery() {
    const roll = ($("dash-filter-roll") && $("dash-filter-roll").value.trim()) || "";
    const decision = ($("dash-filter-decision") && $("dash-filter-decision").value.trim()) || "";
    const params = new URLSearchParams();
    if (roll) params.set("roll_id", roll);
    if (decision) params.set("decision", decision);
    const qs = params.toString();
    return qs ? `?${qs}` : "";
  }

  HMI.refreshDashboard = async function () {
    const qs = buildFilterQuery();
    const exportBtn = $("btn-dash-export");
    if (exportBtn) exportBtn.href = `/api/export_csv${qs}`;

    try {
      const res = await fetch(`/api/history${qs}`);
      if (!res.ok) throw new Error(`History request failed (${res.status})`);
      const data = await res.json();

      const total = Number(data.total_inspections || 0);
      const passCount = Number((data.decision_counts && data.decision_counts.PASS) || 0);
      const passRate = total > 0 ? ((passCount / total) * 100).toFixed(1) : "0.0";

      $("kpi-total").textContent = String(total);
      $("kpi-avg-score").textContent = Number(data.avg_anomaly_score || 0).toFixed(3);
      $("kpi-total-penalty").textContent = String(Number(data.total_four_point_penalty || 0));
      $("kpi-pass-rate").textContent = `${passRate}%`;

      renderBars("dashboard-decision-bars", data.decision_counts, total, {
        PASS: "bar-fill-pass",
        HOLD: "bar-fill-hold",
        REJECT: "bar-fill-reject",
      });
      renderBars("dashboard-defect-bars", data.defect_counts, total, null);

      const tbody = $("dashboard-history-body");
      const records = data.records || [];
      if (records.length === 0) {
        tbody.innerHTML = '<tr><td colspan="8" style="text-align:center; color:var(--text-muted);">No matching inspections.</td></tr>';
        return;
      }

      tbody.innerHTML = records
        .map((rec) => {
          const dec = String(rec.decision || "PASS").toUpperCase();
          const badgeCls =
            dec === "PASS" ? "badge-pass" : dec === "HOLD" ? "badge-hold" : "badge-reject";
          const ts = rec.created_at ? rec.created_at.replace("T", " ").slice(0, 19) : "--";
          return `<tr>
            <td class="mono">${escapeHtml(ts)}</td>
            <td class="mono">${escapeHtml(rec.roll_id || "--")}</td>
            <td class="mono">${escapeHtml(rec.order_id || "--")}</td>
            <td>${escapeHtml(rec.fabric_type || "--")}</td>
            <td class="mono">${escapeHtml(rec.anomaly_class || "normal")}</td>
            <td class="mono">${Number(rec.anomaly_score || 0).toFixed(4)}</td>
            <td class="mono">${Number(rec.four_point_penalty || 0)}</td>
            <td><span class="badge ${badgeCls}">${dec}</span></td>
          </tr>`;
        })
        .join("");
    } catch (err) {
      if (typeof HMI.showToast === "function") {
        HMI.showToast(err.message || "Failed to load dashboard history", "error");
      }
    }
  };

  document.addEventListener("DOMContentLoaded", () => {
    const refreshBtn = $("btn-dash-refresh");
    const rollInput = $("dash-filter-roll");
    const decSelect = $("dash-filter-decision");
    if (refreshBtn) refreshBtn.addEventListener("click", HMI.refreshDashboard);
    if (decSelect) decSelect.addEventListener("change", HMI.refreshDashboard);
    if (rollInput) {
      rollInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") HMI.refreshDashboard();
      });
    }
  });
})();
