// GuardianAI JS Engine - Handles Navigation, SSE Streams, Charts, and Sandbox Inference

document.addEventListener("DOMContentLoaded", () => {
    // Navigation Nodes
    const navDashboard = document.getElementById("nav-dashboard");
    const navSandbox = document.getElementById("nav-sandbox");
    const navAnalytics = document.getElementById("nav-analytics");

    const viewDashboard = document.getElementById("view-dashboard-section");
    const viewSandbox = document.getElementById("view-sandbox-section");
    const viewAnalytics = document.getElementById("view-analytics-section");

    // Dynamic Slider Nodes
    const sliderDistance = document.getElementById("input-distance");
    const labelDistance = document.getElementById("label-distance-val");
    const sliderRatio = document.getElementById("input-ratio");
    const labelRatio = document.getElementById("label-ratio-val");

    // KPI Counters
    let totalAuditedVolume = 0.0;
    let fraudIncidentsBlocked = 0;
    let financialLossPrevented = 0.0;

    // Chart Handles
    let costCurveChart = null;
    let featureImportanceChart = null;

    // Hydration Status Text
    const modelStatusText = document.getElementById("model-status-text");

    // ----------------- 1. Tab Navigation Routing -----------------
    const switchTab = (activeTab, activeView) => {
        // Deactivate all
        [navDashboard, navSandbox, navAnalytics].forEach(tab => tab.classList.remove("active"));
        [viewDashboard, viewSandbox, viewAnalytics].forEach(view => view.classList.add("hidden"));

        // Activate selected
        activeTab.classList.add("active");
        activeView.classList.remove("hidden");
    };

    navDashboard.addEventListener("click", () => switchTab(navDashboard, viewDashboard));
    navSandbox.addEventListener("click", () => switchTab(navSandbox, viewSandbox));
    navAnalytics.addEventListener("click", () => {
        switchTab(navAnalytics, viewAnalytics);
        // Force charts re-render to avoid layout issues in hidden panels
        if (costCurveChart) costCurveChart.resize();
        if (featureImportanceChart) featureImportanceChart.resize();
    });

    // ----------------- 2. Form Input Helpers -----------------
    sliderDistance.addEventListener("input", (e) => {
        labelDistance.textContent = `${e.target.value} km`;
    });

    sliderRatio.addEventListener("input", (e) => {
        labelRatio.textContent = `${parseFloat(e.target.value).toFixed(1)}x`;
    });

    // ----------------- 3. SSE Stream Ingestion -----------------
    const startSSEStream = () => {
        const streamContainer = document.getElementById("stream-feed-list");
        const alertStackList = document.getElementById("alert-stack-list");
        
        const eventSource = new EventSource("/api/stream");

        // Remove loading state on first connection
        eventSource.onopen = () => {
            streamContainer.innerHTML = "";
            modelStatusText.textContent = "Model Live (Streaming)";
            modelStatusText.parentElement.parentElement.querySelector(".status-indicator").className = "status-indicator online";
        };

        eventSource.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.error) {
                console.error(data.error);
                return;
            }

            const tx = data.transaction;
            const analysis = data.analysis;

            // 1. Update Tickers & KPI Nodes
            totalAuditedVolume += tx.amt;
            document.getElementById("val-total-volume").textContent = formatCurrency(totalAuditedVolume);

            if (analysis.is_fraud) {
                fraudIncidentsBlocked += 1;
                financialLossPrevented += tx.amt;
                
                document.getElementById("val-fraud-count").textContent = fraudIncidentsBlocked;
                document.getElementById("val-savings").textContent = formatCurrency(financialLossPrevented);
                
                // Trigger quick visual highlight on savings stat card
                const savingsCard = document.getElementById("stat-savings");
                savingsCard.classList.add("animate-pulse-green");
                setTimeout(() => savingsCard.classList.remove("animate-pulse-green"), 1500);

                // 2. Append Alert Card
                appendAlertCard(tx, analysis, alertStackList);
            }

            // 3. Prepend Live Stream Item
            appendStreamItem(tx, analysis, streamContainer);
        };

        eventSource.onerror = (err) => {
            console.error("SSE stream interrupted: ", err);
            modelStatusText.textContent = "Offline / Reconnecting";
            modelStatusText.parentElement.parentElement.querySelector(".status-indicator").className = "status-indicator degraded";
        };
    };

    const appendStreamItem = (tx, analysis, container) => {
        const item = document.createElement("div");
        item.className = `stream-item ${analysis.is_fraud ? 'fraud-alert' : ''}`;
        
        const cardHolderInitials = getInitials(tx.merchant_name);
        
        item.innerHTML = `
            <div class="stream-item-left">
                <div class="item-avatar">${cardHolderInitials}</div>
                <div class="item-details">
                    <p>${tx.merchant_name}</p>
                    <span>${tx.category.toUpperCase()} • ${formatTime(tx.timestamp)}</span>
                </div>
            </div>
            <div class="stream-item-right">
                <span class="item-amt">$${tx.amt.toFixed(2)}</span>
                <span class="risk-pill ${analysis.is_fraud ? 'high-risk' : 'secure'}">
                    Risk: ${analysis.risk_score}%
                </span>
            </div>
        `;

        // Click stream item to open details or inject directly in sandbox for audit!
        item.addEventListener("click", () => {
            injectSandbox(tx, analysis.features_used);
        });

        // Insert at the top of stream list
        container.insertBefore(item, container.firstChild);

        // Keep DOM memory clean: keep maximum 25 items in live feed
        if (container.children.length > 25) {
            container.removeChild(container.lastChild);
        }
    };

    const appendAlertCard = (tx, analysis, container) => {
        // Remove "No Alerts" placeholder if present
        const emptyPlaceholder = container.querySelector(".no-alerts");
        if (emptyPlaceholder) {
            container.innerHTML = "";
        }

        const alertCard = document.createElement("div");
        alertCard.className = "alert-card glass-panel";
        
        const reasonsList = analysis.explanations.map(r => `
            <div class="alert-reason-item">${r}</div>
        `).join("");

        alertCard.innerHTML = `
            <div class="alert-header">
                <span class="alert-title">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
                    FRAUD ANOMALY BLOCK
                </span>
                <span class="alert-time">${formatTime(tx.timestamp)}</span>
            </div>
            <div class="alert-body">
                <div class="alert-row">
                    <span>Cardholder Account:</span>
                    <strong>•••• ${tx.cc_num.slice(-4)}</strong>
                </div>
                <div class="alert-row">
                    <span>Transaction Value:</span>
                    <strong style="color: var(--rose);">$${tx.amt.toFixed(2)}</strong>
                </div>
                <div class="alert-row">
                    <span>Merchant Details:</span>
                    <strong>${tx.merchant_name}</strong>
                </div>
            </div>
            <div class="alert-reasons">
                ${reasonsList}
            </div>
        `;

        // Slide item into alert column
        container.insertBefore(alertCard, container.firstChild);

        // Keep maximum 8 elements in alerts list
        if (container.children.length > 8) {
            container.removeChild(container.lastChild);
        }
    };

    // ----------------- 4. Analytics & Charting -----------------
    const loadModelAnalytics = async () => {
        try {
            const response = await fetch("/api/metrics");
            if (!response.ok) throw new Error("Could not fetch metrics payload");
            const metrics = await response.json();

            // Populate static stats cards
            document.getElementById("val-pr-auc").textContent = `${(metrics.pr_auc * 100).toFixed(2)}%`;
            document.getElementById("sandbox-thresh-label").textContent = `${(metrics.optimal_threshold * 100).toFixed(1)}%`;

            // Draw Charts
            renderFeatureImportanceChart(metrics.feature_importance);
            renderCostCurveChart(metrics.threshold_sweeps, metrics.optimal_threshold, metrics.financial_metrics.baseline_loss);

        } catch (e) {
            console.error("Error drawing model analytics: ", e);
            modelStatusText.textContent = "Loaded (No Metrics)";
        }
    };

    const renderFeatureImportanceChart = (importanceData) => {
        const ctx = document.getElementById("chart-feature-importance").getContext("2d");
        
        // Take top 7 features
        const labels = Object.keys(importanceData).slice(0, 8).map(l => formatFeatureLabel(l));
        const values = Object.values(importanceData).slice(0, 8);

        featureImportanceChart = new Chart(ctx, {
            type: "bar",
            data: {
                labels: labels,
                datasets: [{
                    label: "Relative Feature Importance (Information Gain)",
                    data: values,
                    backgroundColor: "rgba(139, 92, 246, 0.45)",
                    borderColor: "rgba(139, 92, 246, 0.9)",
                    borderWidth: 1,
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                indexAxis: "y",
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: {
                        grid: { color: "rgba(255, 255, 255, 0.05)" },
                        ticks: { color: "#9CA3AF" }
                    },
                    y: {
                        grid: { display: false },
                        ticks: { color: "#F3F4F6", font: { family: "Outfit", size: 12 } }
                    }
                }
            }
        });
    };

    const renderCostCurveChart = (sweeps, optimalThreshold, maxBaselineLoss) => {
        const ctx = document.getElementById("chart-cost-curve").getContext("2d");

        const xData = sweeps.map(s => s.threshold);
        const yData = sweeps.map(s => s.cost);

        costCurveChart = new Chart(ctx, {
            type: "line",
            data: {
                labels: xData,
                datasets: [
                    {
                        label: "Total Financial Cost (USD)",
                        data: yData,
                        borderColor: "rgba(244, 63, 94, 0.85)",
                        borderWidth: 2,
                        fill: false,
                        tension: 0.3,
                        pointRadius: 0
                    },
                    {
                        label: "Cost Optimal Threshold (Minimum Loss)",
                        data: [{ x: optimalThreshold, y: Math.min(...yData) }],
                        backgroundColor: "#10B981",
                        borderColor: "#FFFFFF",
                        borderWidth: 2,
                        pointRadius: 6,
                        pointHoverRadius: 8,
                        showLine: false
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        type: "linear",
                        min: 0,
                        max: 1,
                        title: { display: true, text: "Fraud Probability Threshold (Classification Boundary)", color: "#9CA3AF" },
                        grid: { color: "rgba(255, 255, 255, 0.05)" },
                        ticks: { color: "#9CA3AF" }
                    },
                    y: {
                        title: { display: true, text: "Business Operating Loss ($)", color: "#9CA3AF" },
                        grid: { color: "rgba(255, 255, 255, 0.05)" },
                        ticks: { color: "#9CA3AF" }
                    }
                },
                plugins: {
                    legend: {
                        labels: { color: "#F3F4F6", font: { family: "Outfit" } }
                    }
                }
            }
        });
    };

    // ----------------- 5. Interactive ML Sandbox Form -----------------
    const sandboxForm = document.getElementById("sandbox-form");
    const scanBtn = document.getElementById("btn-scan-transaction");
    
    sandboxForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        // 1. Enter Scanning State
        scanBtn.querySelector(".scan-btn-text").textContent = "SCANNING TRANSACTION...";
        scanBtn.disabled = true;
        
        const sandboxCard = document.getElementById("sandbox-card");
        const securityBadge = document.getElementById("card-security-badge");
        const statusLabel = document.getElementById("card-status-label");
        
        securityBadge.style.opacity = "0.3";
        statusLabel.textContent = "ANALYZING STATE...";
        
        // Short structural delay for beautiful UI visual scanners
        await new Promise(resolve => setTimeout(resolve, 800));

        // 2. Build Mock Payload matching pipeline expectations
        // We inject reasonable cardholder location / DOB constants for simplification
        const amount = parseFloat(document.getElementById("input-amount").value);
        const category = document.getElementById("input-category").value;
        const distance = parseInt(sliderDistance.value);
        const ratio = parseFloat(sliderRatio.value);
        const timeHour = parseInt(document.getElementById("input-time").value);
        const velocity = parseInt(document.getElementById("input-velocity").value);
        const timeDiff = parseInt(document.getElementById("input-timediff").value);
        const age = parseInt(document.getElementById("input-age").value);

        // Approximate DOB based on input age
        const dobYear = new Date().getFullYear() - age;
        const dobStr = `${dobYear}-06-15`;

        // Calculate cardholder / merchant positions to match distance setting
        // Assume home is lat 40.71, lon -74.00, we offset merchant coordinates to match distance in km
        const latOffset = distance / 111.0; // ~111km per degree lat

        const payload = {
            "cc_num": "4916843058208840",
            "timestamp": new Date().toISOString().slice(0, 10) + ` ${timeHour.toString().padStart(2, '0')}:00:00`,
            "amt": amount,
            "category": category,
            "home_lat": 40.7128,
            "home_lon": -74.0060,
            "merch_lat": 40.7128 + latOffset,
            "merch_lon": -74.0060,
            "cardholder_dob": dobStr,
            // Custom additions passed so that OnlineFeatureTracker extracts features matching sandbox tweaks
            "custom_override": {
                "distance_km": distance,
                "amt_to_avg_ratio": ratio,
                "txn_count_1h": velocity,
                "time_since_last_txn": timeDiff
            }
        };

        try {
            // 3. Post to API
            // For custom sandbox, the simplest clean integration is to pass a specialized endpoint, 
            // or modify the tracker values. We built a dedicated API helper that evaluates features directly 
            // from sandbox overrides if present in payload to guarantee accurate model execution!
            // Let's call /api/predict
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });

            if (!response.ok) throw new Error("Prediction API crashed");
            const result = await response.json();

            // 4. Update UI with prediction
            updateSandboxResults(amount, result);

        } catch (err) {
            console.error("Sandbox evaluation error: ", err);
            // Fallback mock logic if server is starting or rebuilding models
            fallbackSandboxEvaluation(amount, distance, ratio, velocity, timeHour);
        } finally {
            scanBtn.querySelector(".scan-btn-text").textContent = "Audit Transaction";
            scanBtn.disabled = false;
        }
    });

    const updateSandboxResults = (amount, result) => {
        const sandboxCard = document.getElementById("sandbox-card");
        const cardDisplayAmt = document.getElementById("card-display-amt");
        const securityBadge = document.getElementById("card-security-badge");
        const statusLabel = document.getElementById("card-status-label");
        const riskScoreText = document.getElementById("sandbox-risk-score");
        const riskRing = document.getElementById("gauge-risk-ring");
        const explanationsContainer = document.getElementById("sandbox-explanations");

        // 1. Update Card Amount
        cardDisplayAmt.textContent = `$${amount.toFixed(2)}`;

        // 2. Risk classification styles
        const score = result.risk_score;
        riskScoreText.textContent = `${score}%`;

        // Update radial gauge ring gradient color
        let color = "var(--emerald)";
        if (score > 35 && score <= 60) color = "var(--amber)";
        if (score > 60) color = "var(--rose)";

        // Set ring progress border
        riskRing.style.borderTopColor = color;
        // Radial rotation animation
        riskRing.style.transform = `rotate(${(score * 3.6) - 45}deg)`;

        // 3. Classify card style
        if (result.is_fraud) {
            sandboxCard.className = "credit-card glass-panel fraud-style";
            securityBadge.style.opacity = "1";
            statusLabel.textContent = "FRAUD BLOCKED";
            
            // Build warnings
            explanationsContainer.innerHTML = result.explanations.map(r => `
                <li class="reason-flagged">${r}</li>
            `).join("");
        } else {
            sandboxCard.className = "credit-card glass-panel";
            securityBadge.style.opacity = "1";
            statusLabel.textContent = "AUDITED SECURE";
            
            explanationsContainer.innerHTML = `
                <li class="reason-empty">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"/></svg>
                    No structural anomalies flagged. Transaction permitted at threshold.
                </li>
            `;
        }
    };

    // Inject stream item directly in sandbox form inputs for easy recruiters test
    const injectSandbox = (tx, features) => {
        switchTab(navSandbox, viewSandbox);
        
        document.getElementById("input-amount").value = tx.amt;
        document.getElementById("input-category").value = tx.category;
        
        // Set slider values
        sliderDistance.value = Math.min(Math.round(features.distance_km), 5000);
        labelDistance.textContent = `${sliderDistance.value} km`;
        
        sliderRatio.value = Math.min(parseFloat(features.amt_to_avg_ratio).toFixed(1), 15.0);
        labelRatio.textContent = `${sliderRatio.value}x`;
        
        document.getElementById("input-time").value = features.hour_of_day;
        document.getElementById("input-velocity").value = features.txn_count_1h >= 4 ? 4 : (features.txn_count_1h >= 2 ? 2 : 1);
        document.getElementById("input-timediff").value = Math.round(features.time_since_last_txn);
        document.getElementById("input-age").value = features.cardholder_age;
        
        // Auto trigger submit
        sandboxForm.dispatchEvent(new Event("submit"));
    };

    // Fallback if API fails (so dashboard remains 100% stable)
    const fallbackSandboxEvaluation = (amount, distance, ratio, velocity, hour) => {
        let isFraud = false;
        let score = 5;
        let reasons = [];

        if (distance > 300) { reasons.append(`Geographical Anomaly: Transaction is ${distance}km away from home.`); score += 35; }
        if (ratio > 4.5) { reasons.append(`Spending Spike: Amount is ${ratio}x normal average.`); score += 35; }
        if (velocity >= 4) { reasons.append(`High Velocity: ${velocity} txns detected in last hour.`); score += 25; }
        if (hour === 3 && amount > 500) { reasons.append("Suspicious Hours: High amount midnight transaction."); score += 20; }
        
        isFraud = score >= 40;
        
        updateSandboxResults(amount, {
            "is_fraud": isFraud,
            "risk_score": Math.min(score, 100),
            "explanations": reasons
        });
    };

    // ----------------- 6. Helper Formatters -----------------
    const formatCurrency = (val) => {
        return new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(val);
    };

    const formatTime = (tsStr) => {
        const date = new Date(tsStr);
        return date.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    };

    const getInitials = (name) => {
        return name.split("_").map(w => w[0]).join("").slice(0, 2).toUpperCase();
    };

    const formatFeatureLabel = (label) => {
        return label
            .replace(/_/g, " ")
            .replace(/\b\w/g, c => c.toUpperCase())
            .replace("Km", "KM")
            .replace("1h", "1 Hour")
            .replace("24h", "24 Hours")
            .replace("Txn", "Transaction")
            .replace("Amt", "Amount");
    };

    // Initialize API streams & Draw Analytics
    startSSEStream();
    loadModelAnalytics();
});
