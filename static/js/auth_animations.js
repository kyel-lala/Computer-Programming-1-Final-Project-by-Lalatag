/* Animated GNSS Constellation & Waypoint Drift Canvas for Sign In & Sign Up Pages */
document.addEventListener('DOMContentLoaded', () => {
    const canvas = document.getElementById('telemetry-canvas');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const nodes = Array.from({ length: 24 }, (_, idx) => ({
        x: Math.random(),
        y: Math.random(),
        vx: (Math.random() - 0.5) * 0.0014,
        vy: (Math.random() - 0.5) * 0.0014,
        r: idx % 5 === 0 ? 3.5 : 2.1,
        isDriftNode: idx % 5 === 0
    }));

    function resize() {
        canvas.width = canvas.offsetWidth;
        canvas.height = canvas.offsetHeight;
    }
    window.addEventListener('resize', resize);
    resize();

    function render() {
        const w = canvas.width;
        const h = canvas.height;
        ctx.clearRect(0, 0, w, h);

        for (let i = 0; i < nodes.length; i++) {
            const a = nodes[i];
            a.x = (a.x + a.vx + 1) % 1;
            a.y = (a.y + a.vy + 1) % 1;

            const ax = a.x * w;
            const ay = a.y * h;

            for (let j = i + 1; j < nodes.length; j++) {
                const b = nodes[j];
                const bx = b.x * w;
                const by = b.y * h;
                const dist = Math.hypot(ax - bx, ay - by);
                if (dist < 120) {
                    ctx.strokeStyle = `rgba(56, 189, 248, ${(1 - dist / 120) * 0.28})`;
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(ax, ay);
                    ctx.lineTo(bx, by);
                    ctx.stroke();
                }
            }

            ctx.fillStyle = a.isDriftNode ? '#f97316' : '#38bdf8';
            ctx.beginPath();
            ctx.arc(ax, ay, a.r, 0, Math.PI * 2);
            ctx.fill();
        }
        requestAnimationFrame(render);
    }
    render();
});
