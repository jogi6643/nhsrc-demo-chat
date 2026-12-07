"""Approved Knowledge Repository Metadata Registry for NQAS - NHSRC Platform.

Maintains metadata for all authoritative documents:
- Document title
- Issuing organization
- Document type
- Publication date and version
- Effective date
- Source URL or file identifier
- Page count
- Document processing status
"""
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
from pathlib import Path


@dataclass
class DocumentMetadata:
    filename: str
    document_title: str
    issuing_organization: str
    document_type: str
    version: str
    publication_date: str
    effective_date: str
    source_url: str
    page_count: int
    processing_status: str
    description: str

    def to_dict(self) -> dict:
        return asdict(self)


APPROVED_REPOSITORY: Dict[str, DocumentMetadata] = {
    "REV__3_JUNE_1591_NQASA_Guidebook_for_HWC__Sub-centre__03-11-2022__1_.pdf": DocumentMetadata(
        filename="REV__3_JUNE_1591_NQASA_Guidebook_for_HWC__Sub-centre__03-11-2022__1_.pdf",
        document_title="Assessor's Guidebook for Ayushman Arogya Mandir (Sub-centre) - National Quality Assurance Standards",
        issuing_organization="National Health Systems Resource Centre (NHSRC), Ministry of Health & Family Welfare (MoHFW), Government of India",
        document_type="Assessor's Guidebook & Standards",
        version="Rev 3 (June 2022 / Published Nov 2022)",
        publication_date="2022-11-03",
        effective_date="2022-11-03",
        source_url="",
        page_count=182,
        processing_status="Indexed and Grounded",
        description="Comprehensive assessment guidebook containing Areas of Concern A to G, standards, measurable elements, and checkpoints for Ayushman Arogya Mandir Sub-Centres.",
    ),
    "Operational-Guidelines-for-Improving_Quality_Public_Health_Facilities_2021__1_.pdf": DocumentMetadata(
        filename="Operational-Guidelines-for-Improving_Quality_Public_Health_Facilities_2021__1_.pdf",
        document_title="Operational Guidelines for Improving Quality in Public Healthcare Facilities - 2021",
        issuing_organization="National Health Mission, Ministry of Health & Family Welfare (MoHFW), Government of India",
        document_type="Operational Guidelines & Quality Manual",
        version="2021 Edition (ISBN 978-93-82655-26-8)",
        publication_date="2021-01-01",
        effective_date="2021-01-01",
        source_url="",
        page_count=184,
        processing_status="Indexed and Grounded",
        description="National guidelines covering quality management systems, institutional framework, assessment protocols, scoring, Patient Satisfaction Score (PSS), and quality improvement tools (PDCA, 5S, RCA).",
    ),
}

# Documents recognized by NQAS/NHSRC framework that are pending upload/indexing in the repository
PENDING_REPOSITORY_DOCUMENTS = [
    {
        "document_title": "National Quality Assurance Standards for District Hospitals (Volumes 1 & 2)",
        "issuing_organization": "NHSRC / MoHFW",
        "document_type": "Facility Standards",
        "processing_status": "Pending Ingestion (Document not yet in local repository)",
    },
    {
        "document_title": "NQAS Operational Guidelines for Urban Primary Health Centres (UPHC)",
        "issuing_organization": "NHSRC / MoHFW",
        "document_type": "Facility Guidelines",
        "processing_status": "Pending Ingestion (Document not yet in local repository)",
    },
    {
        "document_title": "Kayakalp Guidelines & Assessment Tools",
        "issuing_organization": "MoHFW / NHSRC",
        "document_type": "Cleanliness & Infection Control Guidelines",
        "processing_status": "Pending Ingestion (Document not yet in local repository)",
    },
    {
        "document_title": "Certification Criteria for Integrated Public Health Laboratories (IPHL)",
        "issuing_organization": "NHSRC / MoHFW",
        "document_type": "Laboratory Standards",
        "processing_status": "Pending Ingestion (Document not yet in local repository)",
    },
]


def get_document_metadata(filename: str) -> Optional[DocumentMetadata]:
    """Retrieves metadata for an approved document filename, matching exact or partial filename."""
    if filename in APPROVED_REPOSITORY:
        return APPROVED_REPOSITORY[filename]
    for key, meta in APPROVED_REPOSITORY.items():
        if filename.lower() in key.lower() or key.lower() in filename.lower():
            return meta
    return None


def list_approved_repository() -> List[dict]:
    """Returns all approved repository documents with their processing status."""
    return [m.to_dict() for m in APPROVED_REPOSITORY.values()]
