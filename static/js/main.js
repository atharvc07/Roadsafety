let probChart = null;

async function predict() {
    const loading = document.getElementById('loading');
    const resultCard = document.getElementById('result-card');
    const errorMsg = document.getElementById('error-msg');

    loading.classList.remove('hidden');
    resultCard.classList.add('hidden');
    errorMsg.classList.add('hidden');

    const payload = {
        temperature: parseFloat(document.getElementById('temperature').value) || 65,
        wind_chill: parseFloat(document.getElementById('wind_chill').value) || 60,
        humidity: parseFloat(document.getElementById('humidity').value) || 60,
        pressure: parseFloat(document.getElementById('pressure').value) || 29.9,
        visibility: parseFloat(document.getElementById('visibility').value) || 10,
        wind_speed: parseFloat(document.getElementById('wind_speed').value) || 8,
        precipitation: parseFloat(document.getElementById('precipitation').value) || 0,
        latitude: parseFloat(document.getElementById('latitude').value) || 37.0,
        longitude: parseFloat(document.getElementById('longitude').value) || -95.0,
        distance: parseFloat(document.getElementById('distance').value) || 0.5,
        hour: parseInt(document.getElementById('hour').value) || 12,
        day_of_week: parseInt(document.getElementById('day_of_week').value) || 2,
        month: parseInt(document.getElementById('month').value) || 6,
        is_weekend: document.getElementById('is_weekend').checked ? 1 : 0,
        is_rush_hour: document.getElementById('is_rush_hour').checked ? 1 : 0,
        // Road features
        amenity: document.getElementById('amenity').checked ? 1 : 0,
        bump: document.getElementById('bump').checked ? 1 : 0,
        crossing: document.getElementById('crossing').checked ? 1 : 0,
        give_way: document.getElementById('give_way').checked ? 1 : 0,
        junction: document.getElementById('junction').checked ? 1 : 0,
        no_exit: document.getElementById('no_exit').checked ? 1 : 0,
        railway: document.getElementById('railway').checked ? 1 : 0,
        roundabout: document.getElementById('roundabout').checked ? 1 : 0,
        station: document.getElementById('station').checked ? 1 : 0,
        stop: document.getElementById('stop').checked ? 1 : 0,
        traffic_calming: document.getElementById('traffic_calming').checked ? 1 : 0,
        traffic_signal: document.getElementById('traffic_signal').checked ? 1 : 0,
        turning_loop: document.getElementById('turning_loop').checked ? 1 : 0,
    };

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        loading.classList.add('hidden');

        if (data.error) {
            errorMsg.textContent = '⚠️ ' + data.error;
            errorMsg.classList.remove('hidden');
            return;
        }

        // ── Display result ────────────────────────────────────────
        document.getElementById('result-severity').innerHTML =
            `${data.icon} Severity: <span style="color:${data.color}">${data.severity}</span>`;
        document.getElementById('result-confidence').textContent =
            `Confidence: ${data.confidence}%`;
        document.getElementById('result-desc').textContent = data.description;

        // ── Probability chart ─────────────────────────────────────
        if (probChart) probChart.destroy();
        const ctx = document.getElementById('prob-chart').getContext('2d');
        const labels = Object.keys(data.probabilities);
        const values = Object.values(data.probabilities);
        probChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels,
                datasets: [{
                    label: 'Probability (%)',
                    data: values,
                    backgroundColor: ['#2ecc71', '#f39c12', '#e67e22', '#e74c3c'],
                    borderRadius: 8,
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: { display: false },
                    tooltip: { callbacks: { label: ctx => `${ctx.parsed.y}%` } }
                },
                scales: {
                    y: {
                        beginAtZero: true, max: 100,
                        ticks: { color: '#aaa', callback: v => v + '%' },
                        grid: { color: 'rgba(255,255,255,0.08)' }
                    },
                    x: { ticks: { color: '#ccc' }, grid: { display: false } }
                }
            }
        });

        resultCard.classList.remove('hidden');

    } catch (err) {
        loading.classList.add('hidden');
        errorMsg.textContent = '⚠️ Network error: ' + err.message;
        errorMsg.classList.remove('hidden');
    }
}