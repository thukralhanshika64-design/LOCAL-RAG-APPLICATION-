from fpdf import FPDF

def create_guidelines_pdf():
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Community Guidelines", ln=True, align='C')
    
    pdf.set_font("Arial", size=12)
    pdf.ln(10)
    
    content = [
        "1. Respect others' freedom of speech and opinion.",
        "2. Don't engage in hate speech, harassment, or bullying.",
        "3. Be truthful and authentic in your content.",
        "4. This platform is a safe space for everyone to share their ideas.",
        "5. Avoid posting misleading or harmful content.",
        "6. We encourage constructive feedback and debate.",
        "7. Discrimination based on race, gender, or religion is strictly prohibited.",
        "8. Protect your privacy and the privacy of others.",
        "9. Report any violations to the moderators immediately.",
        "10. These guidelines aim to create a safe and respectful environment for users on the platform."
    ]
    
    for line in content:
        pdf.multi_cell(0, 10, txt=line)
        pdf.ln(2)
        
    pdf.output("Community-Guidelines.pdf")
    print("Community-Guidelines.pdf created successfully.")

if __name__ == "__main__":
    create_guidelines_pdf()
