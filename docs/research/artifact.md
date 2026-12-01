# Artifact contract

Task: template-based research paper outline, not a completed manuscript.
Reference SHA256: bd021a1aab6432de2264162d2a3b23901cc33ea46e54417f805fdf5d9fad2ce9
Reference: user-supplied EdgeLearn DOCX, opened read-only and never edited.
Preserve: Letter portrait; original single-column title section and continuous two-column body geometry; Times New Roman; 24 pt title; 10 pt body/headings; abstract/index terms; five main sections; numbered references.
Replace: all project-specific prose, images, tables, bibliography, author names, affiliations and metadata. Authors are only Author 1, Author 2, Author 3, Author 4. No inherited results or content claims.
Adapt: compact centered author line instead of the source's 2x3 author grid, because only four anonymous author labels were requested. Outline subsections reflect this application. Bibliography is a source map pending final citation formatting.
Content slots: abstract plan; introduction; related-work synthesis; five methodology areas; existing evidence; pending live results; threats; conclusion/future work; references.
Implementation: load reference copy with python-docx, retain original sectPr elements and style definitions, rebuild body, remove inherited image relationships, clear author metadata.
Rendering: standard renderer unavailable because LibreOffice is not installed; installed Word automation used for PDF QA if permitted. See qa_status.json for final status.
