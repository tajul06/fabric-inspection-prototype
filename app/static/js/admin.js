(function () {
  "use strict";

  const HMI = (window.HMI = window.HMI || {});
  const $ = (id) => document.getElementById(id);

  let unlocked = false;

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  HMI.renderSupportCounts = function () {
    const container = $("admin-support-counts");
    if (!container) return;
    const counts = HMI.supportCounts || {};
    const fabrics = ["woven", "knitted"];
    container.innerHTML = fabrics
      .map((fab) => {
        const clsMap = counts[fab] || {};
        const entries = Object.entries(clsMap);
        const summary = entries.length
          ? entries.map(([k, v]) => `${escapeHtml(k)}: ${v}`).join(", ")
          : "No support crops loaded";
        return `<div class="metric-cell">
          <div class="metric-label">${fab} Support Set</div>
          <div class="metric-value" style="white-space:normal; font-size:11px;">${summary}</div>
        </div>`;
      })
      .join("");
  };

  function syncProfileDropdown(profiles) {
    const sel = $("select-profile");
    if (!sel) return;
    const current = sel.value;
    sel.innerHTML = '<option value="">Default (0.995 / 0.996)</option>';
    (profiles || []).forEach((p) => {
      const opt = document.createElement("option");
      opt.value = String(p.id);
      opt.textContent = p.name;
      sel.appendChild(opt);
    });
    sel.value = current;
  }

  async function loadProfiles() {
    try {
      const res = await fetch("/api/profiles");
      if (!res.ok) throw new Error(`Profiles load failed (${res.status})`);
      const data = await res.json();
      const profiles = data.profiles || [];
      HMI.profiles = profiles;
      syncProfileDropdown(profiles);

      const tbody = $("admin-profiles-body");
      if (!tbody) return;
      if (profiles.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align:center; color:var(--text-muted);">No profiles configured.</td></tr>';
        return;
      }
      tbody.innerHTML = profiles
        .map((p) => {
          return `<tr>
            <td><strong>${escapeHtml(p.name)}</strong></td>
            <td class="mono">${Number(p.image_threshold).toFixed(3)}</td>
            <td class="mono">${Number(p.pixel_threshold).toFixed(3)}</td>
            <td class="mono">${Number(p.min_component_area).toFixed(4)}</td>
            <td><span class="badge ${p.active ? "badge-pass" : ""}">${p.active ? "ACTIVE" : "INACTIVE"}</span></td>
            <td><button type="button" class="hmi-btn btn-delete-profile" data-profile-id="${p.id}">Delete</button></td>
          </tr>`;
        })
        .join("");

      const selectProfile = $("select-profile");
      if (selectProfile) {
        const currentVal = selectProfile.value;
        const presetOptions = Array.from(selectProfile.options).filter((opt) =>
          String(opt.value).startsWith("preset:")
        );
        selectProfile.innerHTML = "";
        presetOptions.forEach((opt) => selectProfile.appendChild(opt));
        profiles.forEach((p) => {
          const opt = document.createElement("option");
          opt.value = String(p.id);
          opt.textContent = p.name;
          selectProfile.appendChild(opt);
        });
        if (Array.from(selectProfile.options).some((opt) => opt.value === currentVal)) {
          selectProfile.value = currentVal;
        } else {
          selectProfile.value = "preset:balanced";
        }
      }

      tbody.querySelectorAll(".btn-delete-profile").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const id = btn.getAttribute("data-profile-id");
          if (!id) return;
          try {
            const res = await fetch(`/api/profiles/${encodeURIComponent(id)}`, { method: "DELETE" });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) throw new Error(data.error || "Failed to delete profile");
            await loadProfiles();
            if (typeof HMI.showToast === "function") HMI.showToast("Profile deleted.", "info");
          } catch (err) {
            if (typeof HMI.showToast === "function") HMI.showToast(err.message || "Delete profile failed", "error");
          }
        });
      });
    } catch (err) {
      if (typeof HMI.showToast === "function") {
        HMI.showToast(err.message || "Failed to load profiles", "error");
      }
    }
  }

  HMI.refreshAdmin = function () {
    if (!unlocked) return;
    loadProfiles();
    HMI.renderSupportCounts();
  };

  document.addEventListener("DOMContentLoaded", () => {
    const unlockForm = $("form-admin-unlock");
    if (unlockForm) {
      unlockForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const pin = $("input-admin-pin").value;
        try {
          const res = await fetch("/api/admin/unlock", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pin }),
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok || !data.unlocked) {
            if (typeof HMI.showToast === "function") HMI.showToast("Invalid calibration PIN.", "error");
            return;
          }
          unlocked = true;
          $("admin-pin-gate").classList.add("hidden");
          $("admin-workspace").classList.remove("hidden");
          HMI.refreshAdmin();
        } catch (err) {
          if (typeof HMI.showToast === "function") HMI.showToast(err.message || "Unlock failed", "error");
        }
      });
    }

    const refreshProfilesBtn = $("btn-admin-refresh-profiles");
    if (refreshProfilesBtn) refreshProfilesBtn.addEventListener("click", loadProfiles);

    const createProfileForm = $("form-create-profile");
    if (createProfileForm) {
      createProfileForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const payload = {
          name: $("prof-name").value.trim(),
          description: $("prof-desc").value.trim(),
          image_threshold: parseFloat($("prof-img-thresh").value),
          pixel_threshold: parseFloat($("prof-pix-thresh").value),
          min_component_area: parseFloat($("prof-min-area").value),
        };
        try {
          const res = await fetch("/api/profiles", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.error || "Failed to create profile");
          createProfileForm.reset();
          $("prof-img-thresh").value = "0.50";
          $("prof-pix-thresh").value = "0.55";
          $("prof-min-area").value = "0.001";
          await loadProfiles();
          if (typeof HMI.showToast === "function") HMI.showToast("Fabric profile created.", "info");
        } catch (err) {
          if (typeof HMI.showToast === "function") HMI.showToast(err.message || "Create profile failed", "error");
        }
      });
    }

    document.querySelectorAll(".btn-threshold-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        const imgT = btn.getAttribute("data-image-threshold");
        const pixT = btn.getAttribute("data-pixel-threshold");
        if (imgT && $("prof-img-thresh")) $("prof-img-thresh").value = imgT;
        if (pixT && $("prof-pix-thresh")) $("prof-pix-thresh").value = pixT;
      });
    });

    const supportForm = $("form-admin-support-add");
    if (supportForm) {
      supportForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const fileInput = $("sup-file");
        const file = fileInput && fileInput.files && fileInput.files[0];
        if (!file) return;
        const fd = new FormData();
        fd.append("fabric_type", $("sup-fabric").value);
        fd.append("defect_class", $("sup-class").value.trim());
        fd.append("crop", file);
        try {
          const res = await fetch("/api/support/add", {
            method: "POST",
            body: fd,
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.error || "Failed to add support crop");
          if (data.support_counts) {
            HMI.supportCounts = data.support_counts;
            HMI.renderSupportCounts();
          }
          supportForm.reset();
          if (typeof HMI.showToast === "function") HMI.showToast("Support crop saved and prototypes reloaded.", "info");
        } catch (err) {
          if (typeof HMI.showToast === "function") HMI.showToast(err.message || "Support add failed", "error");
        }
      });
    }

    HMI.renderSupportCounts();
  });
})();
