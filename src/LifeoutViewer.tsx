import React, { useMemo, useRef, useState, useEffect } from "react";
import { Upload, ZoomIn, ZoomOut, RotateCcw, Grid3X3, Maximize2 } from "lucide-react";

const VIEWPORT_PADDING = 20;

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function clampOffsetToViewport(
  nextOffset: { x: number; y: number },
  viewport: { width: number; height: number },
  board: { width: number; height: number }
) {
  const clampAxis = (value: number, viewportSize: number, boardSize: number) => {
    if (boardSize <= 0 || viewportSize <= 0) {
      return VIEWPORT_PADDING;
    }

    const freeSpace = viewportSize - boardSize;

    if (freeSpace >= VIEWPORT_PADDING * 2) {
      return clamp(value, VIEWPORT_PADDING, freeSpace - VIEWPORT_PADDING);
    }

    return clamp(value, freeSpace - VIEWPORT_PADDING, VIEWPORT_PADDING);
  };

  return {
    x: clampAxis(nextOffset.x, viewport.width, board.width),
    y: clampAxis(nextOffset.y, viewport.height, board.height),
  };
}

function parseLifeText(text: string) {
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trimEnd())
    .filter((line) => line.length > 0);

  if (lines.length === 0) {
    return { grid: [] as number[][], width: 0, height: 0, alive: 0 };
  }

  const width = Math.max(...lines.map((l) => l.length));
  let alive = 0;

  const grid = lines.map((line) => {
    const row = Array.from({ length: width }, (_, i) => {
      const ch = line[i] ?? ".";
      const v = ch === "O" || ch === "1" || ch === "X" || ch === "#" ? 1 : 0;
      if (v) alive += 1;
      return v;
    });
    return row;
  });

  return { grid, width, height: lines.length, alive };
}

export default function LifeoutViewer() {
  const [rawText, setRawText] = useState(
    "OOOO....\n.OOO....\n...OO...\n........\n....OOO.\n.....O..\n........\n........"
  );
  const [cellSize, setCellSize] = useState(12);
  const [showGrid, setShowGrid] = useState(true);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const [offset, setOffset] = useState({ x: 20, y: 20 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [viewportSize, setViewportSize] = useState({ width: 0, height: 0 });

  const parsed = useMemo(() => parseLifeText(rawText), [rawText]);
  const boardWidth = parsed.width * cellSize;
  const boardHeight = parsed.height * cellSize;
  const clampedOffset = useMemo(
    () =>
      clampOffsetToViewport(offset, viewportSize, {
        width: boardWidth,
        height: boardHeight,
      }),
    [boardHeight, boardWidth, offset, viewportSize]
  );

  useEffect(() => {
    const wrapper = wrapperRef.current;
    if (!wrapper) return;

    const updateViewportSize = () => {
      setViewportSize({
        width: wrapper.clientWidth,
        height: wrapper.clientHeight,
      });
    };

    updateViewportSize();

    const observer = new ResizeObserver(() => updateViewportSize());
    observer.observe(wrapper);

    return () => observer.disconnect();
  }, []);

  const fitBoardToView = (nextParsed = parsed) => {
    if (!viewportSize.width || !viewportSize.height || nextParsed.width === 0 || nextParsed.height === 0) {
      return;
    }

    const sx = Math.max(2, Math.floor((viewportSize.width - VIEWPORT_PADDING * 2) / nextParsed.width));
    const sy = Math.max(2, Math.floor((viewportSize.height - VIEWPORT_PADDING * 2) / nextParsed.height));
    const nextCell = Math.max(2, Math.min(24, Math.min(sx, sy)));
    const nextBoardWidth = nextParsed.width * nextCell;
    const nextBoardHeight = nextParsed.height * nextCell;

    setCellSize(nextCell);
    setOffset(
      clampOffsetToViewport(
        {
          x: (viewportSize.width - nextBoardWidth) / 2,
          y: (viewportSize.height - nextBoardHeight) / 2,
        },
        viewportSize,
        { width: nextBoardWidth, height: nextBoardHeight }
      )
    );
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !viewportSize.width || !viewportSize.height) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(viewportSize.width * dpr);
    canvas.height = Math.floor(viewportSize.height * dpr);
    canvas.style.width = `${viewportSize.width}px`;
    canvas.style.height = `${viewportSize.height}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.clearRect(0, 0, viewportSize.width, viewportSize.height);
    ctx.fillStyle = "#0b1020";
    ctx.fillRect(0, 0, viewportSize.width, viewportSize.height);

    const { grid, width, height } = parsed;

    ctx.fillStyle = "#111827";
    ctx.fillRect(clampedOffset.x, clampedOffset.y, boardWidth, boardHeight);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (grid[y]?.[x]) {
          const px = clampedOffset.x + x * cellSize;
          const py = clampedOffset.y + y * cellSize;
          ctx.fillStyle = "#f8fafc";
          ctx.fillRect(px, py, cellSize, cellSize);
        }
      }
    }

    if (showGrid && cellSize >= 6) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
      ctx.lineWidth = 1;
      for (let x = 0; x <= width; x++) {
        const px = clampedOffset.x + x * cellSize;
        ctx.beginPath();
        ctx.moveTo(px, clampedOffset.y);
        ctx.lineTo(px, clampedOffset.y + boardHeight);
        ctx.stroke();
      }
      for (let y = 0; y <= height; y++) {
        const py = clampedOffset.y + y * cellSize;
        ctx.beginPath();
        ctx.moveTo(clampedOffset.x, py);
        ctx.lineTo(clampedOffset.x + boardWidth, py);
        ctx.stroke();
      }
    }
  }, [boardHeight, boardWidth, cellSize, clampedOffset, parsed, showGrid, viewportSize]);

  const density =
    parsed.width * parsed.height > 0
      ? (parsed.alive / (parsed.width * parsed.height)) * 100
      : 0;

  const handleFile = async (file: File) => {
    const text = await file.text();
    const nextParsed = parseLifeText(text);
    setRawText(text);
    fitBoardToView(nextParsed);
  };

  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#020617",
        color: "#f8fafc",
        padding: "24px",
        fontFamily: "Inter, system-ui, sans-serif",
        boxSizing: "border-box",
      }}
    >
      <div
        style={{
          maxWidth: "1400px",
          margin: "0 auto",
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 320px), 1fr))",
          gap: "24px",
          alignItems: "start",
        }}
      >
        <div
          style={{
            background: "#0f172a",
            border: "1px solid #1e293b",
            borderRadius: "24px",
            padding: "20px",
          }}
        >
          <h2 style={{ marginTop: 0, marginBottom: "20px", fontSize: "22px" }}>
            Life Board Viewer
          </h2>

          <div style={{ marginBottom: "20px" }}>
            <div style={{ marginBottom: "8px", color: "#94a3b8", fontSize: "14px" }}>
              Load your final board output
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept=".out,.txt,.csv"
              style={{ display: "none" }}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFile(file);
              }}
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              style={buttonStyle}
            >
              <Upload size={16} style={{ marginRight: 8 }} />
              Upload lifeout.out
            </button>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: "12px",
              marginBottom: "20px",
            }}
          >
            <StatCard label="Width" value={parsed.width} />
            <StatCard label="Height" value={parsed.height} />
            <StatCard label="Alive Cells" value={parsed.alive} />
            <StatCard label="Density" value={`${density.toFixed(2)}%`} />
          </div>

          <div style={{ marginBottom: "20px" }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                marginBottom: "8px",
                fontSize: "14px",
              }}
            >
              <span style={{ color: "#cbd5e1" }}>Cell Size</span>
              <span style={{ color: "#94a3b8" }}>{cellSize}px</span>
            </div>
            <input
              type="range"
              min={2}
              max={24}
              step={1}
              value={cellSize}
              onChange={(e) => setCellSize(Number(e.target.value))}
              style={{ width: "100%" }}
            />
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: "8px",
              marginBottom: "12px",
            }}
          >
            <button
              onClick={() => setCellSize((s) => Math.min(24, s + 1))}
              style={buttonStyle}
            >
              <ZoomIn size={16} style={{ marginRight: 8 }} />
              Zoom In
            </button>
            <button
              onClick={() => setCellSize((s) => Math.max(2, s - 1))}
              style={buttonStyle}
            >
              <ZoomOut size={16} style={{ marginRight: 8 }} />
              Zoom Out
            </button>
            <button onClick={() => setShowGrid((v) => !v)} style={buttonStyle}>
              <Grid3X3 size={16} style={{ marginRight: 8 }} />
              {showGrid ? "Hide Grid" : "Show Grid"}
            </button>
            <button
              onClick={() => fitBoardToView()}
              style={buttonStyle}
            >
              <Maximize2 size={16} style={{ marginRight: 8 }} />
              Fit View
            </button>
          </div>

          <button
            onClick={() => {
              setRawText("");
              setOffset({ x: 20, y: 20 });
              setCellSize(12);
            }}
            style={{ ...buttonStyle, width: "100%", marginBottom: "20px" }}
          >
            <RotateCcw size={16} style={{ marginRight: 8 }} />
            Reset Viewer
          </button>

          <div>
            <div style={{ marginBottom: "8px", color: "#94a3b8", fontSize: "14px" }}>
              Paste board text directly
            </div>
            <textarea
              value={rawText}
              onChange={(e) => setRawText(e.target.value)}
              placeholder="Paste the contents of lifeout.out here"
              style={{
                width: "100%",
                minHeight: "180px",
                borderRadius: "16px",
                background: "#020617",
                border: "1px solid #1e293b",
                color: "#f8fafc",
                padding: "12px",
                fontFamily: "monospace",
                fontSize: "13px",
              }}
            />
          </div>
        </div>

        <div
          style={{
            background: "#0f172a",
            border: "1px solid #1e293b",
            borderRadius: "24px",
            padding: "20px",
          }}
        >
          <h2 style={{ marginTop: 0, marginBottom: "20px", fontSize: "22px" }}>
            Board Render
          </h2>

          <div
            ref={wrapperRef}
            style={{
              width: "100%",
              height: "min(760px, calc(100vh - 120px))",
              minHeight: "420px",
              borderRadius: "20px",
              background: "#020617",
              border: "1px solid #1e293b",
              overflow: "hidden",
              cursor: isDragging ? "grabbing" : "grab",
              userSelect: "none",
            }}
            onMouseDown={(e) => {
              if (e.button !== 0) return;
              e.preventDefault();
              setIsDragging(true);
              setDragStart({ x: e.clientX - clampedOffset.x, y: e.clientY - clampedOffset.y });
            }}
            onMouseMove={(e) => {
              if (!isDragging) return;
              setOffset(
                clampOffsetToViewport(
                  { x: e.clientX - dragStart.x, y: e.clientY - dragStart.y },
                  viewportSize,
                  { width: boardWidth, height: boardHeight }
                )
              );
            }}
            onMouseUp={() => setIsDragging(false)}
            onMouseLeave={() => setIsDragging(false)}
            onWheel={(e) => {
              e.preventDefault();
              setCellSize((s) => Math.max(2, Math.min(24, s + (e.deltaY < 0 ? 1 : -1))));
            }}
          >
            <canvas ref={canvasRef} style={{ display: "block" }} />
          </div>
        </div>
      </div>
    </div>
  );
}

function StatCard({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div
      style={{
        borderRadius: "16px",
        background: "#1e293b",
        padding: "12px",
      }}
    >
      <div style={{ color: "#94a3b8", fontSize: "14px" }}>{label}</div>
      <div style={{ fontSize: "20px", fontWeight: 600 }}>{value}</div>
    </div>
  );
}

const buttonStyle: React.CSSProperties = {
  width: "100%",
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  borderRadius: "16px",
  background: "#1e293b",
  color: "#f8fafc",
  border: "1px solid #334155",
  padding: "10px 12px",
  cursor: "pointer",
};