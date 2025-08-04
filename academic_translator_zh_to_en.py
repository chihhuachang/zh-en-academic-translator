import streamlit as st
import google.generativeai as genai
import os
import io
import time
import docx
from docx import Document
import PyPDF2
from PyPDF2.errors import PdfReadError

# --- Constants ---
MAX_CHARS_PER_CHUNK = 2800  # Character limit for each chunk sent to the API
API_CALL_DELAY = 2  # Seconds to wait between API calls to avoid rate limiting

# --- App Documentation ---
# Function: Upload a Traditional Chinese document (.txt, .docx, .pdf), translate it
#           chunk by chunk into academic English, merge the results, and then
#           perform a final refining pass to ensure consistency and quality.
#           Provides download links for both the initial draft and the final refined version.
#
# How to Run:
# 1. Install libraries: pip install streamlit google-generativeai python-docx PyPDF2
# 2. Save this code as `academic_translator_zh_to_en.py`.
# 3. Set your API key: set GOOGLE_API_KEY="YOUR_API_KEY" (Windows) or export GOOGLE_API_KEY="YOUR_API_KEY" (macOS/Linux)
# 4. In your terminal, run: streamlit run academic_translator_zh_to_en.py
# ---

# --- API Key Configuration ---
try:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("Google API key is not set. Please set the GOOGLE_API_KEY environment variable.")
        st.stop()
    genai.configure(api_key=api_key)
except Exception as e:
    st.error(f"Failed to configure Gemini API: {e}")
    st.stop()

# --- Text Extraction Functions (Largely Unchanged) ---
def extract_text_from_file(uploaded_file):
    """Extracts text content from uploaded .txt, .docx, or .pdf files."""
    try:
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        if file_extension == ".txt":
            # Try decoding with UTF-8, fall back to Big5 for traditional Chinese text files
            try:
                extracted_text = uploaded_file.getvalue().decode("utf-8")
            except UnicodeDecodeError:
                st.warning("UTF-8 decoding failed, trying Big5...")
                extracted_text = uploaded_file.getvalue().decode("big5", errors='ignore')
            st.info(f"Successfully read .txt file: {uploaded_file.name}")
        elif file_extension == ".docx":
            document = docx.Document(uploaded_file)
            extracted_text = '\n'.join([para.text for para in document.paragraphs])
            st.info(f"Successfully read .docx file: {uploaded_file.name}")
        elif file_extension == ".pdf":
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            if pdf_reader.is_encrypted:
                st.error("Error: The uploaded PDF file is encrypted.")
                return None
            full_text = []
            for i, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                if not page_text:
                    st.warning(f"No text extracted from page {i+1} of the PDF.", icon="⚠️")
                full_text.append(page_text)
            extracted_text = '\n'.join(filter(None, full_text))
            if not extracted_text.strip():
                st.warning(f"Could not extract any text from the PDF '{uploaded_file.name}'.")
            else:
                st.info(f"Successfully read .pdf file: {uploaded_file.name}")
        else:
            st.error(f"Error: Unsupported file type '{file_extension}'.")
            return None
        return extracted_text.strip()
    except Exception as e:
        st.error(f"An error occurred while reading or parsing the file '{uploaded_file.name}': {e}")
        return None

def split_text_into_chunks(text, max_chars=MAX_CHARS_PER_CHUNK):
    """Splits text into manageable chunks based on paragraphs and character limits."""
    paragraphs = text.split('\n\n')
    chunks = []
    current_chunk = ""
    for paragraph in paragraphs:
        if len(current_chunk) + len(paragraph) + 2 <= max_chars:
            if current_chunk:
                current_chunk += "\n\n" + paragraph
            else:
                current_chunk = paragraph
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = paragraph
            # Handle paragraphs that are themselves longer than the max limit
            while len(current_chunk) > max_chars:
                split_pos = current_chunk.rfind('.', 0, max_chars)
                if split_pos == -1: split_pos = max_chars
                chunks.append(current_chunk[:split_pos+1])
                current_chunk = current_chunk[split_pos+1:].strip()
    if current_chunk:
        chunks.append(current_chunk)
    return chunks

# --- Core Translation and Refining Functions ---

def translate_text(text_to_translate):
    """Translates a chunk of Chinese text to academic English using a detailed prompt."""
    if not text_to_translate:
        return None

    # This prompt is adapted for chunk-by-chunk translation.
    # It focuses on high-fidelity translation of the immediate text segment.
    academic_translation_prompt = """
You are an expert academic translator specializing in scientific and technical papers. Your task is to perform a high-fidelity translation of a segment of a Traditional Chinese academic paper into English.

**Core Principles:**
1.  **Precision and Accuracy:** Translate the original meaning with the highest possible fidelity. Do not interpret, add, or omit information. Ensure all technical terms are translated to their most common and accepted English equivalents.
2.  **Academic Tone:** The output must be formal, objective, and scholarly. Use sophisticated vocabulary appropriate for a peer-reviewed journal. Avoid colloquialisms and contractions.
3.  **Clarity:** The language should be clear, direct, and unambiguous.

**Instructions:**
- Translate the following Traditional Chinese text into formal, academic English.
- Do not add any commentary, greetings, or explanations.
- Provide only the direct English translation of the text provided.

**Input Text:**
    """.strip()

    full_prompt = f"{academic_translation_prompt}\n\n{text_to_translate}"
    model = genai.GenerativeModel('gemini-1.5-flash-latest')

    try:
        response = model.generate_content(full_prompt, stream=True)
        full_translated_text = "".join(chunk.text for chunk in response if hasattr(chunk, 'text') and chunk.text)
        return full_translated_text.strip()
    except Exception as e:
        st.error(f"API call failed during translation of chunk '{text_to_translate[:40]}...': {e}")
        return f"[[Error during translation of chunk: {text_to_translate[:40]}... - {e}]]"

def refine_academic_translation(draft_translation_text):
    """Uses the Gemini API to refine a draft English translation, ensuring consistency and scholarly tone."""
    if not draft_translation_text or not draft_translation_text.strip():
        st.warning("No draft translation text was provided to refine.")
        return None

    # This prompt is designed for the second, "refining" pass.
    refining_prompt_instruction = """
You are a master academic editor specializing in scientific papers for publication in top-tier journals, with expertise in APA 7th Edition. The following text is a draft English translation of a Chinese academic paper that was translated piece by piece and then combined.

**Potential Issues in the Draft:**
1.  Inconsistent terminology between sections.
2.  Awkward phrasing or unnatural sentence flow due to the chunking process.
3.  Lack of a unified, scholarly voice.
4.  Possible minor deviations from APA 7th Edition style conventions (e.g., verb tense).

**Your Task as an Editor:**
1.  **Unify and Refine:** Read the entire text to understand its scope. Then, meticulously edit the draft to produce a single, cohesive, and polished academic paper.
2.  **Ensure Consistency:** Standardize all technical terms throughout the document.
3.  **Improve Flow and Clarity:** Rephrase sentences and adjust paragraph transitions to ensure the entire text reads smoothly and logically, as if it were originally written in English by a native-speaking academic.
4.  **Enforce Academic Tone:** Elevate the language to be formal, objective, and concise. Eliminate any redundancies or overly simplistic phrasing.
5.  **Adhere to APA Style:** Ensure verb tenses are correct (e.g., past tense for methods, present tense for discussion of results) and the overall style is appropriate for an APA-formatted paper.
6.  **Final Output:** Provide only the final, edited English text. Do not include any apologies, explanations, or introductory phrases like "Here is the refined version."

**Draft English Text to Refine:**
    """.strip()

    full_refining_prompt = f"{refining_prompt_instruction}\n\n{draft_translation_text}"

    # Using the Pro model is recommended for higher-quality refining tasks.
    model = genai.GenerativeModel('gemini-1.5-pro-latest')
    st.info("Sending the draft translation to the model for final academic refinement...")

    try:
        response = model.generate_content(full_refining_prompt, stream=True)
        refined_text = "".join(chunk.text for chunk in response if hasattr(chunk, 'text') and chunk.text)
        return refined_text.strip()
    except Exception as e:
        st.error(f"API call failed during the refining process: {e}")
        return f"[[Error during refinement: {e}]]"

# --- Docx Creation ---
def create_docx_from_text(text_content, base_filename, suffix=""):
    """Creates a .docx file in memory from a string of text."""
    try:
        document = Document()
        for paragraph in text_content.split('\n'):
            document.add_paragraph(paragraph)
        docx_buffer = io.BytesIO()
        document.save(docx_buffer)
        docx_buffer.seek(0)
        docx_filename = f"{base_filename}{suffix}.docx"
        return {'name': docx_filename, 'data': docx_buffer}, None
    except Exception as e:
        error_message = f"Failed to create Docx file '{base_filename}{suffix}.docx': {e}"
        st.error(error_message)
        return {'name': None, 'data': None}, error_message

# --- Streamlit App Interface ---
st.set_page_config(page_title="Academic Translator (ZH -> EN)", layout="wide")
st.title("🎓 Academic Paper Translator (Traditional Chinese ➔ English)")
st.caption("Upload a document, and Gemini will perform a high-fidelity academic translation, followed by an editorial refinement pass.")

col1, col2 = st.columns([2, 3])
uploaded_file = None
base_filename = None

with col1:
    st.subheader("Step 1: Upload Your Document")
    uploaded_file = st.file_uploader(
        "Choose a Chinese document to translate (.txt, .docx, .pdf)", type=['txt', 'docx', 'pdf'], key="file_uploader"
    )
    if uploaded_file is not None:
        st.markdown(f"**File Uploaded:** `{uploaded_file.name}`")
        base_filename = os.path.splitext(uploaded_file.name)[0]
    translate_button = st.button("Start Translation & Refinement", key="translate_btn", disabled=uploaded_file is None, type="primary")

# --- Output Panes for Draft and Final Versions ---
with col2:
    st.subheader("Draft Translation (Initial Pass)")
    draft_result_placeholder = st.empty()
    draft_result_placeholder.text_area(
        label="draft_translation_label", value="The initial draft translation will appear here...", height=300,
        key="draft_result_text_area", disabled=True, label_visibility="collapsed"
    )
    draft_download_placeholder = st.empty()

    st.markdown("---")

    st.subheader("Final Refined Version (After Editorial Pass)")
    refined_result_placeholder = st.empty()
    refined_result_placeholder.text_area(
        label="refined_translation_label", value="The final, edited version will appear here...", height=300,
        key="refined_result_text_area", disabled=True, label_visibility="collapsed"
    )
    refined_download_placeholder = st.empty()

progress_placeholder = st.empty()

# --- Main Execution Logic ---
if translate_button:
    if uploaded_file:
        # Clear previous results
        draft_download_placeholder.empty()
        refined_download_placeholder.empty()
        progress_placeholder.empty()
        draft_result_placeholder.text_area("draft_processing", value="Processing...", height=300, disabled=True, label_visibility="collapsed")
        refined_result_placeholder.text_area("refined_waiting", value="Waiting for the initial translation to complete...", height=300, disabled=True, label_visibility="collapsed")

        with st.spinner(f"Reading and parsing '{uploaded_file.name}'..."):
            extracted_text = extract_text_from_file(uploaded_file)

        if extracted_text and extracted_text.strip():
            st.success("Successfully extracted text from the document!")

            # Step 2: Chunking
            with st.spinner("Splitting text into manageable chunks..."):
                text_chunks = split_text_into_chunks(extracted_text, MAX_CHARS_PER_CHUNK)
                total_chunks = len(text_chunks)
            if total_chunks == 0:
                st.warning("Could not split the text into any chunks.")
                st.stop()
            st.info(f"Text has been split into {total_chunks} chunks for translation.")

            # Step 3: Translate each chunk
            translated_chunks = []
            errors_in_translation = False
            progress_bar = progress_placeholder.progress(0)
            status_text = progress_placeholder.text(f"Translating chunk 1 of {total_chunks}...")

            for i, chunk in enumerate(text_chunks):
                chunk_num = i + 1
                status_text.text(f"Draft Translation: Processing chunk {chunk_num} of {total_chunks}...")
                translated_chunk = translate_text(chunk)
                if translated_chunk and "[[Error during translation" not in translated_chunk:
                    translated_chunks.append(translated_chunk)
                else:
                    errors_in_translation = True
                    translated_chunks.append(f"\n--- DRAFT TRANSLATION FAILED FOR CHUNK {chunk_num} ---\n{translated_chunk or 'Unknown error'}\n---")
                    st.error(f"An error occurred while translating chunk {chunk_num}.")
                progress_bar.progress(chunk_num / total_chunks)
                if chunk_num < total_chunks: time.sleep(API_CALL_DELAY)
            
            status_text.text("Initial draft translation complete. Merging results...")

            # Step 4: Combine draft results and provide for download
            draft_final_text = "\n\n".join(translated_chunks)
            draft_result_placeholder.text_area(
                "draft_result_updated", value=draft_final_text, height=300, key="draft_updated", label_visibility="collapsed"
            )
            if errors_in_translation:
                st.warning("Some text chunks failed to translate. Please review the draft.")
            else:
                st.success("All text chunks have been successfully translated into a first draft!")

            docx_data_draft, docx_error_draft = create_docx_from_text(draft_final_text, base_filename, "_Draft_Translation")
            if not docx_error_draft and docx_data_draft['data']:
                draft_download_placeholder.download_button(
                    label=f"📥 Download Draft Translation ({docx_data_draft['name']})", data=docx_data_draft['data'],
                    file_name=docx_data_draft['name'], mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document'
                )

            # Step 5: Refine the combined translation
            status_text.text("Performing final editorial refinement...")
            progress_bar.progress(0) # Reset progress for the refinement step
            with st.spinner("AI editor is now refining the entire document for consistency and flow... Please wait."):
                refined_text = refine_academic_translation(draft_final_text)
                progress_bar.progress(1) # Refinement is a single step
                status_text.text("Academic refinement complete!")

            if refined_text and "[[Error during refinement" not in refined_text:
                refined_result_placeholder.text_area(
                    "refined_result_updated", value=refined_text, height=300, key="refined_updated", label_visibility="collapsed"
                )
                st.success("AI editorial refinement is complete!")
                
                # Provide download for the final refined version
                docx_data_refined, docx_error_refined = create_docx_from_text(refined_text, base_filename, "_Final_Refined_Version")
                if not docx_error_refined and docx_data_refined['data']:
                    refined_download_placeholder.download_button(
                        label=f"📥 Download Final Refined Version ({docx_data_refined['name']})", data=docx_data_refined['data'],
                        file_name=docx_data_refined['name'], mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                        key='download_docx_refined'
                    )
            else:
                refined_result_placeholder.text_area(
                    "refined_result_error", value=f"AI refinement failed or returned no result.\n{refined_text or 'See error messages above for details.'}", height=300, key="refined_error", label_visibility="collapsed"
                )
                st.error("The AI refinement step failed.")

        elif extracted_text is not None and not extracted_text.strip():
            st.warning("The uploaded file does not contain any text to translate.")
            draft_result_placeholder.text_area("draft_no_text", value="No text was extracted from the file.", height=300, disabled=True, label_visibility="collapsed")
        else: # Handle case where extraction function returned None
            st.error("Failed to extract text from the document. Cannot proceed.")
            draft_result_placeholder.text_area("draft_extract_fail", value="File reading or text extraction failed.", height=300, disabled=True, label_visibility="collapsed")