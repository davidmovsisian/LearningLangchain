from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

def create_test_pdf(filename):
    doc = SimpleDocTemplate(filename, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []

    # 1. Add Title and Narrative Text
    elements.append(Paragraph("Annual Artificial Intelligence Research Report 2024", styles['Title']))
    elements.append(Spacer(1, 12))
    
    text_content = """
    This document outlines the progress of autonomous systems in the fiscal year 2024. 
    The industry has seen a 40% increase in the adoption of large language models across 
    healthcare and finance sectors. We observed that RAG (Retrieval-Augmented Generation) 
    architectures, specifically Multi-Vector systems, have significantly reduced hallucination 
    rates in production environments.
    """
    elements.append(Paragraph(text_content, styles['Normal']))
    elements.append(Spacer(1, 24))

    # 2. Add a Data Table
    elements.append(Paragraph("Table 1: Quarterly Revenue Growth by Department", styles['Heading2']))
    elements.append(Spacer(1, 10))
    
    # Table Data: Header + 4 Rows
    data = [
        ['Department', 'Q1 Revenue', 'Q2 Revenue', 'Growth %'],
        ['Cloud Services', '$1.2M', '$1.5M', '25%'],
        ['AI Infrastructure', '$0.8M', '$1.1M', '37.5%'],
        ['Edge Computing', '$0.4M', '$0.45M', '12.5%'],
        ['Consulting', '$0.3M', '$0.32M', '6.6%']
    ]
    
    # Style the table
    t = Table(data, colWidths=[120, 100, 100, 80])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    
    elements.append(t)
    elements.append(Spacer(1, 24))

    # 3. Add more narrative text to test chunking
    further_analysis = """
    In conclusion, the 'AI Infrastructure' department showed the highest growth rate as 
    indicated in the table above. Future projections suggest that cloud-native 
    implementations will continue to dominate the market share.
    """
    elements.append(Paragraph(further_analysis, styles['Normal']))

    # Build the PDF
    doc.build(elements)
    print(f"File '{filename}' created successfully.")

if __name__ == "__main__":
    create_test_pdf("report.pdf")