import React, { useEffect, useState } from 'react'

function PdfViewer({
  sourceName,
  pageCount,
  currentPage,
  onPageChange,
  highlightRectsByPage = {},
  annotatedPdfUrl = null,
  isHighlighting = false,
}) {
  const [zoom, setZoom] = useState(100)
  const [pageInput, setPageInput] = useState(String(currentPage || 1))

  useEffect(() => {
    setPageInput(String(currentPage || 1))
  }, [currentPage])

  const total = Math.max(1, pageCount || 1)
  const safePage = Math.min(total, Math.max(1, currentPage || 1))
  const pageRects = highlightRectsByPage[safePage] || []
  const encodedSource = encodeURIComponent(sourceName || '')
  const pageImgUrl = `/api/documents/${encodedSource}/pdf/page/${safePage}?zoom=2.0`
  const openUrl = `${annotatedPdfUrl || `/api/documents/${encodedSource}/pdf`}#page=${safePage}`

  const handleZoomOut = () => setZoom((z) => Math.max(60, z - 15))
  const handleZoomIn = () => setZoom((z) => Math.min(200, z + 15))

  const commitPageInput = () => {
    const parsed = parseInt(pageInput, 10)
    if (!Number.isNaN(parsed) && parsed >= 1 && parsed <= total) {
      onPageChange?.(parsed)
    } else {
      setPageInput(String(safePage))
    }
  }

  return (
    <div className="relative flex min-h-0 flex-1 flex-col bg-[#f4f5f7]">
      {/* Minimalist Top Toolbar */}
      <div className="flex items-center justify-between gap-2 border-b border-black/[0.06] bg-white px-4 py-2.5">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={handleZoomOut}
            title="Zoom out"
            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full border border-black/[0.08] bg-white text-sm text-text-main hover:bg-black/[0.03]"
          >
            −
          </button>
          <span className="min-w-[46px] text-center text-xs font-medium text-text-main tabular-nums">
            {zoom}%
          </span>
          <button
            type="button"
            onClick={handleZoomIn}
            title="Zoom in"
            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full border border-black/[0.08] bg-white text-sm text-text-main hover:bg-black/[0.03]"
          >
            +
          </button>
          {isHighlighting && (
            <span className="ml-2 inline-flex items-center gap-1.5 rounded-full bg-yellow-100 px-2.5 py-0.5 text-[11px] font-medium text-amber-900">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-500" />
              Highlighting
            </span>
          )}
          {!isHighlighting && pageRects.length > 0 && (
            <span className="ml-2 inline-flex items-center gap-1.5 rounded-full bg-yellow-100 px-2.5 py-0.5 text-[11px] font-medium text-amber-900">
              <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
              {pageRects.length} {pageRects.length === 1 ? 'match' : 'matches'}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <a
            href={openUrl}
            target="_blank"
            rel="noreferrer"
            title="Open PDF in new tab"
            className="flex h-7 w-7 items-center justify-center rounded-full border border-black/[0.08] bg-white text-text-muted hover:bg-black/[0.03] hover:text-text-main"
          >
            <i className="fa-solid fa-up-right-from-square text-[11px]" />
          </a>
          <a
            href={annotatedPdfUrl || `/api/documents/${encodedSource}/pdf`}
            download={`${annotatedPdfUrl ? 'annotated_' : ''}${sourceName || 'document.pdf'}`}
            title={annotatedPdfUrl ? 'Download annotated PDF' : 'Download PDF'}
            className="flex h-7 w-7 items-center justify-center rounded-full border border-black/[0.08] bg-white text-text-muted hover:bg-black/[0.03] hover:text-text-main"
          >
            <i className="fa-solid fa-download text-[11px]" />
          </a>
          <button
            type="button"
            onClick={() => window.open(openUrl, '_blank', 'noopener,noreferrer')}
            title="Print PDF"
            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-full border border-black/[0.08] bg-white text-text-muted hover:bg-black/[0.03] hover:text-text-main"
          >
            <i className="fa-solid fa-print text-[11px]" />
          </button>
        </div>
      </div>

      {/* Clean Light Canvas with Floating White Sheet */}
      <div className="min-h-0 flex-1 overflow-auto px-5 py-6 pb-20">
        <div
          className="relative mx-auto overflow-hidden rounded-md bg-white shadow-[0_10px_36px_rgba(17,17,26,0.08)] ring-1 ring-black/[0.05] transition-all duration-150"
          style={{ width: `${zoom}%`, maxWidth: 'none' }}
        >
          <img
            key={pageImgUrl}
            src={pageImgUrl}
            alt={`${sourceName} — Page ${safePage}`}
            draggable={false}
            className="block h-auto w-full select-none"
          />

          {/* Crisp Start-to-End Yellow Highlight Overlays */}
          {pageRects.map((rect, idx) => (
            <div
              key={idx}
              style={{
                left: `${Math.max(0, rect.x - 0.35)}%`,
                top: `${Math.max(0, rect.y - 0.12)}%`,
                width: `${Math.min(100, rect.w + 0.7)}%`,
                height: `${Math.min(100, rect.h + 0.24)}%`,
              }}
              className="pointer-events-none absolute rounded-[3px] bg-[#ffeb3b]/55 mix-blend-multiply transition-opacity duration-200"
            />
          ))}
        </div>
      </div>

      {/* Floating Bottom Page Navigation Pill */}
      <div className="pointer-events-none absolute inset-x-0 bottom-4 flex justify-center">
        <div className="pointer-events-auto flex items-center gap-1.5 rounded-full border border-black/[0.08] bg-white/95 px-2.5 py-1.5 text-xs shadow-[0_8px_24px_rgba(17,17,26,0.10)] backdrop-blur-md">
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() => onPageChange?.(safePage - 1)}
            title="Previous page"
            className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-full text-text-muted hover:bg-black/[0.05] hover:text-text-main disabled:cursor-not-allowed disabled:opacity-35"
          >
            <i className="fa-solid fa-chevron-up text-[10px]" />
          </button>

          <input
            type="text"
            inputMode="numeric"
            value={pageInput}
            onChange={(e) => setPageInput(e.target.value)}
            onBlur={commitPageInput}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.currentTarget.blur()
              }
            }}
            className="w-8 rounded-md border border-black/[0.08] bg-[#f7f7f8] py-0.5 text-center text-xs font-semibold text-text-main outline-none focus:border-apple-blue tabular-nums"
          />

          <span className="text-text-muted tabular-nums">/ {total}</span>

          <button
            type="button"
            disabled={safePage >= total}
            onClick={() => onPageChange?.(safePage + 1)}
            title="Next page"
            className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-full text-text-muted hover:bg-black/[0.05] hover:text-text-main disabled:cursor-not-allowed disabled:opacity-35"
          >
            <i className="fa-solid fa-chevron-down text-[10px]" />
          </button>
        </div>
      </div>
    </div>
  )
}

export default PdfViewer
