document.addEventListener("DOMContentLoaded", () => {
    const dataElement = document.getElementById("inspection-data");
    const canvasA = document.getElementById("inspector-canvas-a");
    const canvasB = document.getElementById("inspector-canvas-b");
    const canvasDiff = document.getElementById("inspector-canvas-diff");
    const readout = document.getElementById("pixel-readout");

    if (!dataElement || !canvasA || !canvasB || !canvasDiff || !readout) return;

    const inspectionData = JSON.parse(dataElement.textContent);
    const inputA = inspectionData.inputA;
    const inputB = inspectionData.inputB;

    const SIZE = 72;
    const CELL_SIZE = 10;

    const validValues = [...inputA.flat(), ...inputB.flat()]
        .filter(value => typeof value === "number" && Number.isFinite(value));

    const minValue = Math.min(...validValues);
    const maxValue = Math.max(...validValues);

    const midValue = (minValue + maxValue) / 2;

    document.getElementById("legend-min").textContent =
        `Minimum: ${minValue.toFixed(2)}`;

    document.getElementById("legend-mid").textContent =
        `Middle: ${midValue.toFixed(2)}`;

    document.getElementById("legend-max").textContent =
        `Maximum: ${maxValue.toFixed(2)}`;

    let selectedPixel = null;

    function getColor(value) {
        if (value === null || !Number.isFinite(value)) {
            return "#777777";
        }

        const range = maxValue - minValue;
        const ratio = range === 0 ? 0.5 : (value - minValue) / range;

        const red = Math.round(255 * ratio);
        const blue = Math.round(255 * (1 - ratio));
        const green = Math.round(180 * (1 - Math.abs(ratio - 0.5) * 2));

        return `rgb(${red}, ${green}, ${blue})`;
    }

    function drawRaster(canvas, values) {
        const context = canvas.getContext("2d");

        context.clearRect(0, 0, canvas.width, canvas.height);

        for (let row = 0; row < SIZE; row++) {
            for (let col = 0; col < SIZE; col++) {
                const value = values[row][col];

                context.fillStyle = getColor(value);
                context.fillRect(
                    col * CELL_SIZE,
                    row * CELL_SIZE,
                    CELL_SIZE,
                    CELL_SIZE
                );
            }
        }

        context.strokeStyle = "rgba(255, 255, 255, 0.12)";
        context.lineWidth = 0.5;

        for (let i = 0; i <= SIZE; i++) {
            const position = i * CELL_SIZE;

            context.beginPath();
            context.moveTo(position, 0);
            context.lineTo(position, canvas.height);
            context.stroke();

            context.beginPath();
            context.moveTo(0, position);
            context.lineTo(canvas.width, position);
            context.stroke();
        }

        if (selectedPixel) {
            context.strokeStyle = "#ffffff";
            context.lineWidth = 2;

            context.strokeRect(
                selectedPixel.col * CELL_SIZE + 1,
                selectedPixel.row * CELL_SIZE + 1,
                CELL_SIZE - 2,
                CELL_SIZE - 2
            );
        }
    }

    function drawDifference() {
        const context = canvasDiff.getContext("2d");

        context.clearRect(0, 0, canvasDiff.width, canvasDiff.height);

        const differences = [];

        for (let row = 0; row < SIZE; row++) {
            for (let col = 0; col < SIZE; col++) {
                const valueA = inputA[row][col];
                const valueB = inputB[row][col];

                if (
                    typeof valueA === "number" && Number.isFinite(valueA) &&
                    typeof valueB === "number" && Number.isFinite(valueB)
                ) {
                    differences.push(valueB - valueA);
                }
            }
        }

        const maxAbsDifference = Math.max(
            ...differences.map(value => Math.abs(value)),
            0
        );

        for (let row = 0; row < SIZE; row++) {
            for (let col = 0; col < SIZE; col++) {
                const valueA = inputA[row][col];
                const valueB = inputB[row][col];

                let color = "#777777";

                if (
                    typeof valueA === "number" && Number.isFinite(valueA) &&
                    typeof valueB === "number" && Number.isFinite(valueB)
                ) {
                    const difference = valueB - valueA;
                    const ratio = maxAbsDifference === 0
                        ? 0
                        : Math.min(Math.abs(difference) / maxAbsDifference, 1);

                    const intensity = Math.round(255 * (1 - ratio));

                    if (difference < 0) {
                        color = `rgb(${intensity}, ${intensity}, 255)`;
                    } else if (difference > 0) {
                        color = `rgb(255, ${intensity}, ${intensity})`;
                    } else {
                        color = "#ffffff";
                    }
                }

                context.fillStyle = color;
                context.fillRect(
                    col * CELL_SIZE,
                    row * CELL_SIZE,
                    CELL_SIZE,
                    CELL_SIZE
                );
            }
        }

        if (selectedPixel) {
            context.strokeStyle = "#000000";
            context.lineWidth = 2;

            context.strokeRect(
                selectedPixel.col * CELL_SIZE + 1,
                selectedPixel.row * CELL_SIZE + 1,
                CELL_SIZE - 2,
                CELL_SIZE - 2
            );
        }
    }

    function formatValue(value) {
        return value === null || !Number.isFinite(value)
            ? "Missing"
            : value.toFixed(4);
    }

    function updateReadout(row, col) {
        const valueA = inputA[row][col];
        const valueB = inputB[row][col];

        const difference =
            typeof valueA === "number" && Number.isFinite(valueA) &&
            typeof valueB === "number" && Number.isFinite(valueB)
                ? formatValue(valueB - valueA)
                : "Unavailable";

        readout.innerHTML = `
            <h3>Selected Pixel</h3>
            <p><strong>Row:</strong> ${row} | <strong>Column:</strong> ${col}</p>
            <p><strong>Input A SWE:</strong> ${formatValue(valueA)}</p>
            <p><strong>Input B SWE:</strong> ${formatValue(valueB)}</p>
            <p><strong>Difference (B âˆ’ A):</strong> ${difference}</p>
        `;
    }

    function handleCanvasClick(event) {
        const canvas = event.currentTarget;
        const rect = canvas.getBoundingClientRect();

        const col = Math.floor(
            ((event.clientX - rect.left) / rect.width) * SIZE
        );

        const row = Math.floor(
            ((event.clientY - rect.top) / rect.height) * SIZE
        );

        selectedPixel = { row, col };

        drawRaster(canvasA, inputA);
        drawRaster(canvasB, inputB);
        drawDifference();
        updateReadout(row, col);
    }

    canvasA.addEventListener("click", handleCanvasClick);
    canvasB.addEventListener("click", handleCanvasClick);

    drawRaster(canvasA, inputA);
    drawRaster(canvasB, inputB);
    drawDifference();
});
