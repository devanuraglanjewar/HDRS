import React, { useState, useRef, useEffect, useMemo } from 'react'
import axios from 'axios'

function ControlCenter({ status, fetchStatus, showToast, onLibraryEmpty, onBenchmarkReset, setLoadingOverlay }) {
  const [ingestTab, setIngestTab] = useState('upload')
  const [docName, setDocName] = useState('')
  const [docText, setDocText] = useState('')
  const [isTextIngesting, setIsTextIngesting] = useState(false)

  // File upload state
  const [isDragOver, setIsDragOver] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadingFilename, setUploadingFilename] = useState('')
  const [isUploading, setIsUploading] = useState(false)
  const fileInputRef = useRef(null)

  // ChromaDB Explorer state
  const [dbInfo, setDbInfo] = useState(null)
  const [isDbLoading, setIsDbLoading] = useState(false)
  const [dbSourceFilter, setDbSourceFilter] = useState('all')
  const [dbSearch, setDbSearch] = useState('')
  const [dbPage, setDbPage] = useState(1)
  const [dbPageSize, setDbPageSize] = useState(50)
  const [expandedChunkId, setExpandedChunkId] = useState(null)
  const [treeOpen, setTreeOpen] = useState({
    databases: true,
    db: true,
    schemas: true,
    collection: true,
    tables: true,
    columns: false,
  })

  const toggleTreeNode = (key) => {
    setTreeOpen((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  const fetchDbInspector = async (opts = {}) => {
    const targetPage = opts.page ?? dbPage
    const targetPageSize = opts.pageSize ?? dbPageSize
    const targetSource = opts.source ?? dbSourceFilter
    const targetSearch = opts.search ?? dbSearch
    setIsDbLoading(true)
    try {
      const params = new URLSearchParams({
        page: String(targetPage),
        page_size: String(targetPageSize),
        include_embeddings: 'true',
      })
      if (targetSource && targetSource !== 'all') params.set('source', targetSource)
      if (targetSearch && targetSearch.trim()) params.set('search', targetSearch.trim())
      const res = await axios.get(`/api/db/inspect?${params.toString()}`)
      setDbInfo(res.data)
    } catch (e) {
      console.error('Failed to inspect ChromaDB', e)
    } finally {
      setIsDbLoading(false)
    }
  }

  useEffect(() => {
    fetchDbInspector({ page: dbPage, pageSize: dbPageSize, source: dbSourceFilter, search: dbSearch })
  }, [dbPage, dbPageSize, dbSourceFilter])

  const filteredRecords = useMemo(() => {
    const recs = dbInfo?.records || []
    const q = dbSearch.trim().toLowerCase()
    if (!q) return recs
    return recs.filter((rec) =>
      (rec.text || '').toLowerCase().includes(q) ||
      (rec.source || '').toLowerCase().includes(q) ||
      (rec.id || '').toLowerCase().includes(q)
    )
  }, [dbInfo, dbSearch])

  // Handle text area ingestion
  const handleTextIngest = async () => {
    if (!docName.trim() || !docText.trim()) {
      showToast('Document Name and Content cannot be empty!', 'warning')
      return
    }

    setIsTextIngesting(true)
    setLoadingOverlay?.({ show: true, message: 'Uploading text into the database...', progress: 0 })
    try {
      const res = await axios.post('/api/ingest/text', {
        text: docText,
        source_name: docName
      })
      showToast(`Ingested successfully! Added ${res.data.chunks_added} chunks.`, 'success')
      setDocName('')
      setDocText('')
      fetchStatus()
      fetchDbInspector()
    } catch (e) {
      showToast(`Ingestion failed: ${e.response?.data?.detail || e.message}`, 'error')
    } finally {
      setIsTextIngesting(false)
      setLoadingOverlay?.({ show: false, message: '', progress: null })
    }
  }

  // Handle file drop zone click
  const handleZoneClick = () => {
    fileInputRef.current.click()
  }

  // Handle file select/drag-drop
  const processFile = async (file) => {
    if (!file) return

    setUploadingFilename(file.name)
    setIsUploading(true)
    setUploadProgress(0)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await axios.post('/api/ingest/file', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: (progressEvent) => {
          const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total)
          setUploadProgress(percent)
          setLoadingOverlay?.({ show: true, message: 'Uploading file into the database...', progress: percent })
        }
      })
      showToast(`File uploaded! Ingested ${res.data.chunks_added} chunks.`, 'success')
      fetchStatus()
      fetchDbInspector()
    } catch (e) {
      showToast(`Upload failed: ${e.response?.data?.detail || e.message}`, 'error')
    } finally {
      setTimeout(() => {
        setIsUploading(false)
        setUploadingFilename('')
        setUploadProgress(0)
      }, 1500)
    }
  }

  const handleFileChange = (e) => {
    if (e.target.files.length > 0) {
      processFile(e.target.files[0])
    }
  }

  const handleDragOver = (e) => {
    e.preventDefault()
    setIsDragOver(true)
  }

  const handleDragLeave = () => {
    setIsDragOver(false)
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setIsDragOver(false)
    if (e.dataTransfer.files.length > 0) {
      processFile(e.dataTransfer.files[0])
    }
  }

  // Clear Database
  const handleClearDb = async () => {
    if (!confirm('Are you sure you want to delete the database? This action clears all vector collections.')) return

    try {
      const res = await axios.post('/api/db/clear')
      showToast(res.data.message, 'success')
      if (res.data?.benchmark_reset) {
        onBenchmarkReset?.()
      }
      onLibraryEmpty?.()
      fetchStatus()
      fetchDbInspector()
    } catch (e) {
      showToast(`Clear failed: ${e.response?.data?.detail || e.message}`, 'error')
    }
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">

      {/* Left: Document Ingestion */}
      <div className="lg:col-span-8 apple-panel p-4 sm:p-6">
        <div className="border-b border-border-light pb-4 mb-6">
          <h3 className="text-base font-bold text-text-main flex items-center gap-2">
            <i className="fa-solid fa-sliders text-apple-blue"></i> Document Ingestion
          </h3>
          <p className="text-[11px] text-text-muted mt-0.5 font-medium">Add text documents or PDF files to compile the RAG knowledge corpus</p>
        </div>

        {/* Ingest Tabs */}
        <div className="flex border-b border-border-light mb-6 gap-6">
          <button
            onClick={() => setIngestTab('upload')}
            className={`flex items-center gap-2 pb-3 font-bold text-xs border-b-2 ${ingestTab === 'upload'
              ? 'border-apple-blue text-apple-blue'
              : 'border-transparent text-text-muted hover:text-text-main'
              }`}
          >
            <i className="fa-solid fa-file-pdf"></i> Upload File
          </button>

          <button
            onClick={() => setIngestTab('paste')}
            className={`flex items-center gap-2 pb-3 font-bold text-xs border-b-2 ${ingestTab === 'paste'
              ? 'border-apple-blue text-apple-blue'
              : 'border-transparent text-text-muted hover:text-text-main'
              }`}
          >
            <i className="fa-solid fa-keyboard"></i> Paste Text
          </button>
        </div>

        {/* File Ingest Tab */}
        {ingestTab === 'upload' && (
          <div>
            <div
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={handleZoneClick}
              className={`border border-dashed rounded-xl p-10 text-center cursor-pointer bg-base-light flex flex-col items-center justify-center ${isDragOver ? 'border-apple-blue bg-apple-blue/5' : 'border-border-accent hover:border-apple-blue/30'
                }`}
            >
              <i className="fa-solid fa-cloud-arrow-up text-3xl text-text-muted mb-3"></i>
              <h4 className="text-xs font-bold text-text-main mb-1">Drag & drop files here</h4>
              <p className="text-[10px] text-text-muted mb-4">Supports PDF, TXT, MD, and JSON files</p>
              <span className="px-4 py-2 rounded-lg border border-border-light bg-surface-light hover:bg-base-light text-xs font-semibold text-text-main select-none pointer-events-none shadow-sm">
                Browse Files
              </span>
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileChange}
                accept=".pdf,.docx,.txt,.md,.json"
                className="hidden"
              />
            </div>

            {isUploading && (
              <div className="mt-5 bg-surface-light border border-border-light p-4 rounded-xl shadow-sm">
                <div className="flex justify-between items-center text-xs font-bold mb-2">
                  <span className="text-text-main truncate max-w-[80%]">{uploadingFilename}</span>
                  <span className="text-apple-blue">{uploadProgress}%</span>
                </div>
                <div className="w-full h-1 bg-border-light rounded-full overflow-hidden">
                  <div
                    style={{ width: `${uploadProgress}%` }}
                    className="h-full bg-apple-blue"
                  ></div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Text Area Ingest Tab */}
        {ingestTab === 'paste' && (
          <div className="flex flex-col gap-4">
            <div className="flex flex-col gap-1.5">
              <label className="text-[9px] uppercase tracking-wider font-bold text-text-muted">Source/Document Name</label>
              <input
                type="text"
                value={docName}
                onChange={(e) => setDocName(e.target.value)}
                placeholder="e.g., Space_Exploration_History.txt"
                className="w-full bg-surface-light border border-border-light rounded-lg text-xs text-text-main p-3 outline-none focus:border-apple-blue"
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <label className="text-[9px] uppercase tracking-wider font-bold text-text-muted">Document Content</label>
              <textarea
                rows="6"
                value={docText}
                onChange={(e) => setDocText(e.target.value)}
                placeholder="Paste the content of the article or document here..."
                className="w-full bg-surface-light border border-border-light rounded-lg text-xs text-text-main p-3 outline-none focus:border-apple-blue resize-y leading-relaxed"
              ></textarea>
            </div>

            <button
              onClick={handleTextIngest}
              disabled={isTextIngesting}
              className="bg-text-main text-white px-4 py-2.5 rounded-lg text-xs font-bold self-start hover:bg-text-main/90 flex items-center gap-2"
            >
              <i className="fa-solid fa-plus"></i> Ingest Document
            </button>
          </div>
        )}
      </div>

      {/* Right: Info Panel & Database Operations */}
      <div className="flex flex-col gap-6 lg:col-span-4">

        {/* System configuration status card */}
        <div className="apple-panel p-6 flex flex-col justify-between">
          <div className="border-b border-border-light pb-4 mb-4">
            <h3 className="text-base font-bold text-text-main flex items-center gap-2">
              <i className="fa-solid fa-shield-halved text-apple-blue"></i> System Config
            </h3>
          </div>

          <div className="flex flex-col gap-4 flex-grow justify-center mb-6">
            <div className="flex flex-col">
              <span className="text-[9px] text-text-muted uppercase font-bold tracking-wider">Active Embedder</span>
              <span className="text-xs font-semibold mt-0.5 text-text-main">
                Gemini gemini-embedding-001 (3072 dims)
              </span>
            </div>

            <div className="flex flex-col">
              <span className="text-[9px] text-text-muted uppercase font-bold tracking-wider">Active Generator</span>
              <span className="text-xs font-semibold mt-0.5 text-text-main">
                {status.active_generator || 'gemini-3.6-flash (API)'}
              </span>
              {status.ollama_available && (
                <span className="text-[10px] mt-0.5 text-apple-green font-semibold">
                  <i className="fa-solid fa-circle-check mr-1"></i>Local · No quota limits
                </span>
              )}
            </div>

            <div className="flex flex-col">
              <span className="text-[9px] text-text-muted uppercase font-bold tracking-wider">Vector DB Engine</span>
              <span className="text-xs font-semibold text-text-main mt-0.5">{status.vector_store_type}</span>
            </div>

            <div className="flex flex-col">
              <span className="text-[9px] text-text-muted uppercase font-bold tracking-wider">API Key Configuration</span>
              <span className={`text-xs font-bold mt-0.5 ${status.gemini_api_key_configured ? 'text-apple-green' : 'text-apple-red'
                }`}>
                {status.gemini_api_key_configured ? 'Configured (Active)' : 'Missing GOOGLE_API_KEY'}
              </span>
            </div>
          </div>

          <div className="border-t border-border-light pt-5">
            <h4 className="text-xs font-bold text-apple-red mb-1">Database Maintenance</h4>
            <p className="text-[10px] text-text-muted mb-4 leading-normal font-medium">
              Deleting the database removes all ingested documents and vector indices.
            </p>
            <button
              onClick={handleClearDb}
              className="w-full bg-apple-red hover:bg-red-600 text-white font-bold text-xs py-3 px-4 rounded-lg flex items-center justify-center gap-2 shadow-sm"
            >
              <i className="fa-solid fa-trash-can"></i> Clear Database
            </button>
          </div>
        </div>

      </div>

      {/* Bottom Full-Width: Official ChromaDB Light UI Explorer with Left Schema & Table Tree */}
      <div className="lg:col-span-12 overflow-hidden rounded-2xl border border-zinc-200 bg-white shadow-[0_2px_12px_rgba(0,0,0,0.03)]">
        {/* Top Chroma-style Header Bar */}
        <div className="flex flex-col gap-3 border-b border-zinc-200 bg-[#fafafa] px-5 py-3.5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            {/* Official ChromaDB-inspired tri-color mark */}
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-zinc-200 bg-white shadow-2xs">
              <div className="flex items-center gap-0.5">
                <span className="h-3 w-1 rounded-full bg-[#ff642e]" />
                <span className="h-4 w-1 rounded-full bg-[#f59e0b]" />
                <span className="h-3 w-1 rounded-full bg-[#38bdf8]" />
              </div>
            </div>

            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm font-bold text-zinc-900">ChromaDB Explorer</span>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                  {dbInfo?.connection_mode || 'local_persistent'}
                </span>
              </div>
              <div className="text-[11px] text-zinc-500">
                Collection <span className="font-mono font-semibold text-zinc-800">{dbInfo?.collection_name || 'rag_documents'}</span> · {dbInfo?.total_chunks ?? status.indexed_chunks_count ?? 0} records · {dbInfo?.total_sources ?? 0} tables
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[220px]">
              <i className="fa-solid fa-magnifying-glass absolute left-3 top-1/2 -translate-y-1/2 text-[11px] text-zinc-400"></i>
              <input
                type="text"
                value={dbSearch}
                onChange={(e) => setDbSearch(e.target.value)}
                placeholder="Search documents, metadata, or IDs..."
                className="w-full rounded-lg border border-zinc-200 bg-white py-1.5 pl-8 pr-3 text-xs text-zinc-800 placeholder:text-zinc-400 outline-none focus:border-zinc-400 shadow-2xs"
              />
            </div>

            <button
              onClick={() => fetchDbInspector({ page: 1 })}
              disabled={isDbLoading}
              className="rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-xs font-semibold text-zinc-700 hover:bg-zinc-50 disabled:opacity-50 flex items-center gap-1.5 cursor-pointer shadow-2xs transition-colors"
            >
              <i className={`fa-solid fa-rotate text-[11px] ${isDbLoading ? 'fa-spin' : ''}`}></i>
              Refresh
            </button>
          </div>
        </div>

        {/* 2-Pane Body: Left Schema & Table Tree + Right Table Data */}
        <div className="flex flex-col lg:flex-row min-h-[430px]">
          {/* LEFT SIDEBAR: Database -> Schema -> Collection -> Tables Tree */}
          <aside className="w-full lg:w-72 shrink-0 border-b lg:border-b-0 lg:border-r border-zinc-200 bg-[#fafafa] p-3 select-none overflow-y-auto max-h-[500px]">
            <div className="mb-2 px-1.5 text-[10px] font-bold uppercase tracking-wider text-zinc-400">
              Object Explorer
            </div>

            {/* Level 1: Databases */}
            <button
              type="button"
              onClick={() => toggleTreeNode('databases')}
              className="flex w-full items-center gap-1.5 rounded-md px-1.5 py-1 text-left text-xs font-semibold text-zinc-700 hover:bg-zinc-200/60 cursor-pointer"
            >
              <i className={`fa-solid fa-chevron-${treeOpen.databases ? 'down' : 'right'} w-3 text-[9px] text-zinc-400`} />
              <i className="fa-solid fa-folder text-[#f59e0b] text-xs" />
              <span>Databases</span>
            </button>

            {treeOpen.databases && (
              <div className="ml-3 mt-0.5 border-l border-zinc-200 pl-2">
                {/* Level 2: chromadb */}
                <button
                  type="button"
                  onClick={() => toggleTreeNode('db')}
                  className="flex w-full items-center gap-1.5 rounded-md px-1.5 py-1 text-left text-xs font-semibold text-zinc-800 hover:bg-zinc-200/60 cursor-pointer"
                >
                  <i className={`fa-solid fa-chevron-${treeOpen.db ? 'down' : 'right'} w-3 text-[9px] text-zinc-400`} />
                  <i className="fa-solid fa-database text-sky-600 text-xs" />
                  <span className="font-mono">chromadb</span>
                </button>

                {treeOpen.db && (
                  <div className="ml-3 mt-0.5 border-l border-zinc-200 pl-2">
                    {/* Level 3: Schemas */}
                    <button
                      type="button"
                      onClick={() => toggleTreeNode('schemas')}
                      className="flex w-full items-center gap-1.5 rounded-md px-1.5 py-1 text-left text-xs font-semibold text-zinc-700 hover:bg-zinc-200/60 cursor-pointer"
                    >
                      <i className={`fa-solid fa-chevron-${treeOpen.schemas ? 'down' : 'right'} w-3 text-[9px] text-zinc-400`} />
                      <i className="fa-solid fa-diagram-project text-[#f59e0b] text-xs" />
                      <span>Schemas</span>
                    </button>

                    {treeOpen.schemas && (
                      <div className="ml-3 mt-0.5 border-l border-zinc-200 pl-2">
                        {/* Level 4: Collection (rag_documents) */}
                        <button
                          type="button"
                          onClick={() => toggleTreeNode('collection')}
                          className="flex w-full items-center gap-1.5 rounded-md px-1.5 py-1 text-left text-xs font-semibold text-zinc-800 hover:bg-zinc-200/60 cursor-pointer"
                        >
                          <i className={`fa-solid fa-chevron-${treeOpen.collection ? 'down' : 'right'} w-3 text-[9px] text-zinc-400`} />
                          <i className="fa-solid fa-layer-group text-sky-600 text-xs" />
                          <span className="truncate font-mono">{dbInfo?.collection_name || 'rag_documents'}</span>
                        </button>

                        {treeOpen.collection && (
                          <div className="ml-3 mt-0.5 border-l border-zinc-200 pl-2 space-y-1">
                            {/* Level 5a: Tables */}
                            <div>
                              <button
                                type="button"
                                onClick={() => toggleTreeNode('tables')}
                                className="flex w-full items-center justify-between gap-1.5 rounded-md px-1.5 py-1 text-left text-xs font-semibold text-zinc-700 hover:bg-zinc-200/60 cursor-pointer"
                              >
                                <span className="flex items-center gap-1.5">
                                  <i className={`fa-solid fa-chevron-${treeOpen.tables ? 'down' : 'right'} w-3 text-[9px] text-zinc-400`} />
                                  <i className="fa-solid fa-folder-open text-[#f59e0b] text-xs" />
                                  <span>Tables</span>
                                </span>
                                <span className="rounded bg-zinc-200/80 px-1.5 py-0.5 font-mono text-[9px] text-zinc-600">
                                  {(dbInfo?.sources?.length ?? 0) + 1}
                                </span>
                              </button>

                              {treeOpen.tables && (
                                <div className="ml-3 mt-0.5 border-l border-zinc-200 pl-2 space-y-0.5">
                                  {/* All Records virtual table */}
                                  <button
                                    type="button"
                                    onClick={() => { setDbSourceFilter('all'); setDbPage(1) }}
                                    className={`flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[11px] transition-colors cursor-pointer ${
                                      dbSourceFilter === 'all'
                                        ? 'bg-sky-50 font-semibold text-sky-900 ring-1 ring-sky-200'
                                        : 'text-zinc-600 hover:bg-zinc-200/50'
                                    }`}
                                  >
                                    <span className="flex items-center gap-1.5 min-w-0">
                                      <i className={`fa-solid fa-table text-[10px] ${dbSourceFilter === 'all' ? 'text-sky-600' : 'text-zinc-400'}`} />
                                      <span className="truncate font-mono">all_records</span>
                                    </span>
                                    <span className="shrink-0 font-mono text-[10px] text-zinc-400">
                                      {dbInfo?.total_chunks ?? 0}
                                    </span>
                                  </button>

                                  {/* Source-specific tables */}
                                  {(dbInfo?.sources || []).map((src) => {
                                    const isSelected = dbSourceFilter === src.source
                                    return (
                                      <button
                                        key={src.source}
                                        type="button"
                                        onClick={() => { setDbSourceFilter(src.source); setDbPage(1) }}
                                        title={src.source}
                                        className={`flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[11px] transition-colors cursor-pointer ${
                                          isSelected
                                            ? 'bg-sky-50 font-semibold text-sky-900 ring-1 ring-sky-200'
                                            : 'text-zinc-600 hover:bg-zinc-200/50'
                                        }`}
                                      >
                                        <span className="flex items-center gap-1.5 min-w-0">
                                          <i className={`fa-solid fa-table text-[10px] ${isSelected ? 'text-sky-600' : 'text-zinc-400'}`} />
                                          <span className="truncate">{src.source}</span>
                                        </span>
                                        <span className="shrink-0 font-mono text-[10px] text-zinc-400">
                                          {src.chunks_count}
                                        </span>
                                      </button>
                                    )
                                  })}
                                </div>
                              )}
                            </div>

                            {/* Level 5b: Columns / Schema Fields */}
                            <div>
                              <button
                                type="button"
                                onClick={() => toggleTreeNode('columns')}
                                className="flex w-full items-center gap-1.5 rounded-md px-1.5 py-1 text-left text-xs font-semibold text-zinc-700 hover:bg-zinc-200/60 cursor-pointer"
                              >
                                <i className={`fa-solid fa-chevron-${treeOpen.columns ? 'down' : 'right'} w-3 text-[9px] text-zinc-400`} />
                                <i className="fa-solid fa-table-columns text-zinc-400 text-xs" />
                                <span>Columns (Schema)</span>
                              </button>

                              {treeOpen.columns && (
                                <div className="ml-4 mt-0.5 space-y-1 border-l border-zinc-200 pl-2 py-1">
                                  {(dbInfo?.schema || [
                                    { name: 'id', type: 'uuid' },
                                    { name: 'embedding', type: 'float32[]' },
                                    { name: 'document', type: 'text' },
                                    { name: 'metadata.source', type: 'string' },
                                    { name: 'metadata.chunk_index', type: 'integer' },
                                    { name: 'metadata.page', type: 'int | null' },
                                  ]).map((col) => (
                                    <div key={col.name} className="flex items-center justify-between gap-2 text-[10px] px-1">
                                      <span className="font-mono text-zinc-700 truncate">{col.name}</span>
                                      <span className="font-mono text-zinc-400 shrink-0">{col.type}</span>
                                    </div>
                                  ))}
                                </div>
                              )}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </aside>

          {/* RIGHT PANE: Selected Table Data Grid */}
          <div className="flex-1 min-w-0 flex flex-col bg-white">
            {/* Active Table Breadcrumb & Schema Pills */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-white px-4 py-2.5">
              <div className="flex items-center gap-1.5 text-xs text-zinc-500 min-w-0">
                <i className="fa-solid fa-table text-sky-600 text-[11px]" />
                <span className="font-mono text-zinc-400">Tables</span>
                <span className="text-zinc-300">/</span>
                <span className="truncate font-mono font-bold text-zinc-900">
                  {dbSourceFilter === 'all' ? 'all_records' : dbSourceFilter}
                </span>
              </div>
              <div className="text-[11px] font-medium text-zinc-500">
                Showing <strong className="text-zinc-800">{filteredRecords.length}</strong> row{filteredRecords.length === 1 ? '' : 's'}
              </div>
            </div>

            {filteredRecords.length ? (
              <div className="overflow-x-auto max-h-[460px] overflow-y-auto flex-1">
                <table className="w-full text-left border-collapse">
                  <thead className="sticky top-0 z-10 bg-[#fafafa] border-b border-zinc-200 text-[11px] font-semibold text-zinc-500">
                    <tr>
                      <th className="py-2.5 px-4">ID</th>
                      <th className="py-2.5 px-4">Document</th>
                      <th className="py-2.5 px-4">Embedding</th>
                      <th className="py-2.5 px-4">Metadata</th>
                      <th className="py-2.5 px-4 text-right">Page</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-100 text-xs bg-white">
                    {filteredRecords.map((rec) => {
                      const isExpanded = expandedChunkId === rec.id
                      return (
                        <tr
                          key={rec.id}
                          onClick={() => setExpandedChunkId(isExpanded ? null : rec.id)}
                          className={`cursor-pointer align-top transition-colors ${isExpanded ? 'bg-amber-50/40' : 'hover:bg-zinc-50/80'}`}
                        >
                          <td className="py-3 px-4 whitespace-nowrap">
                            <span
                              className="inline-block max-w-[115px] truncate rounded-md border border-zinc-200 bg-zinc-50 px-2 py-0.5 font-mono text-[10px] text-zinc-700"
                              title={rec.id}
                            >
                              {rec.id}
                            </span>
                          </td>

                          <td className="py-3 px-4 text-zinc-800 max-w-[400px]">
                            <div className={isExpanded ? 'whitespace-pre-wrap leading-relaxed text-zinc-900' : 'line-clamp-2 text-zinc-600'}>
                              {rec.text}
                            </div>
                            {isExpanded && (
                              <div className="mt-3 space-y-2.5">
                                <div className="rounded-xl border border-zinc-200 bg-[#fafafa] p-3">
                                  <div className="mb-1.5 text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                                    Record Metadata
                                  </div>
                                  <pre className="text-[11px] font-mono text-zinc-700 overflow-x-auto">
                                    {JSON.stringify(rec.metadata, null, 2)}
                                  </pre>
                                </div>
                                {rec.embedding && (
                                  <div className="rounded-xl border border-zinc-200 bg-[#fafafa] p-3" onClick={(e) => e.stopPropagation()}>
                                    <div className="mb-1.5 flex items-center justify-between gap-2">
                                      <span className="text-[10px] font-bold uppercase tracking-wider text-zinc-400">
                                        Embedding Vector (float32[{rec.embedding_dim}])
                                      </span>
                                      <button
                                        type="button"
                                        onClick={() => {
                                          navigator.clipboard?.writeText(JSON.stringify(rec.embedding))
                                          showToast?.('Copied embedding vector to clipboard.', 'success')
                                        }}
                                        className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-[10px] font-semibold text-zinc-600 hover:bg-zinc-100 cursor-pointer"
                                      >
                                        Copy Vector
                                      </button>
                                    </div>
                                    <div className="max-h-28 overflow-y-auto font-mono text-[10px] leading-relaxed text-zinc-600 break-all">
                                      [{rec.embedding.join(', ')}]
                                    </div>
                                  </div>
                                )}
                              </div>
                            )}
                          </td>

                          <td className="py-3 px-4 whitespace-nowrap">
                            {rec.embedding_dim ? (
                              <div className="flex flex-col gap-1">
                                <span className="inline-flex w-fit items-center rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-800">
                                  float32[{rec.embedding_dim}]
                                </span>
                                <span className="font-mono text-[10px] text-zinc-400 max-w-[155px] truncate">
                                  [{rec.embedding_preview?.join(', ')}...]
                                </span>
                              </div>
                            ) : (
                              <span className="text-[10px] text-zinc-400">—</span>
                            )}
                          </td>

                          <td className="py-3 px-4">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span
                                className="inline-flex items-center rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 text-[10px] font-medium text-sky-800 max-w-[150px] truncate"
                                title={rec.source}
                              >
                                {rec.source}
                              </span>
                              <span className="inline-flex items-center rounded-md border border-zinc-200 bg-zinc-50 px-1.5 py-0.5 font-mono text-[10px] text-zinc-600">
                                chunk:{rec.chunk_index ?? 0}
                              </span>
                            </div>
                          </td>

                          <td className="py-3 px-4 text-right font-mono text-[11px] text-zinc-500 whitespace-nowrap">
                            {rec.page ?? '—'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="flex-1 flex items-center justify-center bg-white px-5 py-12 text-center text-xs text-zinc-500">
                {isDbLoading ? 'Loading ChromaDB records...' : 'No records found in this table. Upload a document above to populate ChromaDB.'}
              </div>
            )}

            {/* Pagination Footer */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-zinc-200 bg-[#fafafa] px-4 py-2.5 text-[11px] text-zinc-600">
              <div className="flex items-center gap-2">
                <span>
                  Page <strong className="text-zinc-900">{dbInfo?.page ?? 1}</strong> of{' '}
                  <strong className="text-zinc-900">{dbInfo?.total_pages ?? 1}</strong>
                </span>
                <span className="text-zinc-300">•</span>
                <span>
                  Total: <strong className="text-zinc-900">{dbInfo?.total_filtered ?? filteredRecords.length}</strong> records
                </span>
              </div>

              <div className="flex items-center gap-2">
                <select
                  value={dbPageSize}
                  onChange={(e) => { setDbPageSize(Number(e.target.value)); setDbPage(1) }}
                  aria-label="Rows per page"
                  className="rounded-md border border-zinc-200 bg-white px-2 py-1 text-[11px] font-medium text-zinc-700 outline-none cursor-pointer"
                >
                  <option value={25}>25 / page</option>
                  <option value={50}>50 / page</option>
                  <option value={100}>100 / page</option>
                  <option value={200}>200 / page</option>
                </select>

                <button
                  type="button"
                  onClick={() => setDbPage((p) => Math.max(1, p - 1))}
                  disabled={(dbInfo?.page ?? 1) <= 1 || isDbLoading}
                  className="rounded-md border border-zinc-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 cursor-pointer"
                >
                  Prev
                </button>
                <button
                  type="button"
                  onClick={() => setDbPage((p) => Math.min(dbInfo?.total_pages ?? 1, p + 1))}
                  disabled={(dbInfo?.page ?? 1) >= (dbInfo?.total_pages ?? 1) || isDbLoading}
                  className="rounded-md border border-zinc-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-zinc-700 hover:bg-zinc-100 disabled:opacity-40 cursor-pointer"
                >
                  Next
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

    </div>
  )
}

export default ControlCenter
