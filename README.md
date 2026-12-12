Chhatra Sansad AI
A local, document-aware AI assistant for student parliament, debate
preparation, research, and strategic discussion.

Chhatra Sansad AI is a desktop application built with Python and
CustomTkinter. It runs a locally downloaded Qwen instruction model and
can retrieve relevant passages from your own documents to answer
document-based questions.

The application is designed to work locally after the model has been
downloaded. It does not require an external AI API key.
Features
- Local AI inference: Uses Hugging Face Transformers with Qwen 2.5
  instruction models.
- Multiple model choices: Qwen2.5 0.5B, 1.5B, 3B, and 7B Instruct.
- Document question-answering: Searches your files and supplies
  relevant passages to the model.
- Three response modes:
  - auto --- uses retrieved document passages when relevant;
    otherwise answers in general mode.
  - docs --- answers strictly from retrieved passages and provides
    source references.
  - general --- answers without searching the document library.
- Document library: Add, remove, refresh, or select an existing
  folder of documents.
- Supported file formats: .txt, .md, .pdf, and .docx.
- BM25 retrieval: Uses a lightweight lexical search system to rank
  relevant document chunks.
- Editable personality and response style: Customize the
  assistant's system instructions.
- Generation controls: Adjust maximum new tokens and temperature.
- Persistent settings: Saves selected document folder,
  personality, style, and generation settings.
- Responsive interface: Model loading and text generation run in
  background threads so the GUI can remain responsive.
- Streaming responses: Displays generated text as it is produced.
Technology stack
  Component                           Technology
  Programming language                Python
Desktop interface                   CustomTkinter
Language model runtime              PyTorch
Model loading and text generation   Hugging Face Transformers
Default model                       Qwen/Qwen2.5-1.5B-Instruct
Document parsing                    pypdf, python-docx
Document retrieval                  Custom BM25 implementation
Settings storage                    JSON
Project structure
Chhatra-Sansad-AI/
├── chhatra_sansad_gui.py
├── docs/
│   └── Add your .txt, .md, .pdf, and .docx files here
└── chhatra_sansad_settings.json   # Created by the application
The settings file is generated when settings are saved. The document
folder can also be changed from inside the application.
Requirements
- Windows, Linux, or macOS with a supported Python installation.
- Python 3.10 or newer is recommended.
- Internet connection for the first model download.
- Sufficient RAM and storage for the selected model.
- An NVIDIA GPU is optional. A compatible CUDA-enabled PyTorch
  installation is required to use it.
Larger models require substantially more memory. The default 1.5B model
is intended as a balance between size and capability.
Installation
1. Clone the repository
git clone https://github.com/your-username/Chhatra-Sansad-AI.git
cd Chhatra-Sansad-AI
Replace the repository URL with your actual GitHub repository URL.
2. Create and activate a virtual environment
python -m venv .venv
Windows:
.venv\Scripts\activate
macOS / Linux:
source .venv/bin/activate
3. Install dependencies
python -m pip install --upgrade pip
pip install customtkinter torch transformers accelerate pypdf python-docx
For NVIDIA GPU acceleration, install the PyTorch build that matches your
system using the official selector:

https://pytorch.org/get-started/locally/

Check whether PyTorch can access CUDA:
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
If it prints False, the application can still attempt to run on the
CPU, but generation may be slower.
4. Run the application
python chhatra_sansad_gui.py
On the first launch, the application automatically loads the default
model:
Qwen/Qwen2.5-1.5B-Instruct
The model files are downloaded from Hugging Face on first use. Later
launches can use the cached model without downloading it again.
Using the application
Chat
Enter a question in the chat box and press Send. You can also use
Ctrl + Enter to send a message.
Response modes
  Mode                                Behaviour
  auto                              Retrieves relevant passages; uses
document mode when passages are
found, otherwise general mode

  docs                              Uses only retrieved document
passages; if none are found,
responds that the documents do not
cover the question
general                           Does not search documents; responds
using the model's general knowledge
Add documents
1. Open Document Library.
2. Select Add Files.
3. Choose one or more .txt, .md, .pdf, or .docx files.
4. The application copies selected files into the active document
   folder and refreshes the index.
You can also select Choose Existing Folder... to use a folder that
already contains your documents.

Use Refresh Index after changing files outside the application.

PDF note: The current parser extracts selectable text from PDFs.
Scanned/image-only PDFs may need OCR before their contents can be
searched.
Customize the assistant
Open Personality & Style to edit:
- The assistant's personality prompt.
- Its response style and formatting instructions.
Save your changes using Save Personality or Save Settings.
Generation settings
Open Generation Settings to adjust:
- Maximum new tokens.
- Temperature.
Higher token limits can produce longer answers and use more memory.
Higher temperature can make responses more varied.
Model selection
Choose a model from the model selector and click Load / Switch
Model.

Available choices in the current code:
- Qwen/Qwen2.5-0.5B-Instruct
- Qwen/Qwen2.5-1.5B-Instruct
- Qwen/Qwen2.5-3B-Instruct
- Qwen/Qwen2.5-7B-Instruct
The first use of a model may download several gigabytes. Larger models
need more system memory and may not fit on every GPU.
How document question-answering works
1. The application reads supported files from the selected document
   folder.
2. Each document is divided into overlapping text chunks.
3. A BM25 search index is built from those chunks.
4. When a question is asked in auto or docs mode, the search system
   ranks chunks by relevance.
5. Up to four top-ranked passages are supplied as context to the
   language model.
6. In strict docs mode, the assistant is instructed to answer only
   from those passages and identify the source passages.
Important distinction: This is retrieval-augmented question
answering (RAG-style), not model fine-tuning. Adding a document does not
retrain Qwen or permanently teach new facts to its weights. The
application reads and indexes the documents so it can retrieve relevant
information when needed.
Data and privacy
- The model runs locally through PyTorch and Transformers.
- Documents are read from the selected local folder.
- Imported documents are copied into the active document folder.
- Application settings are stored in chhatra_sansad_settings.json.
- Hugging Face downloads model files on first use; after caching, the
  model can run offline.
- Do not add confidential documents to a shared or public repository.
The current application rebuilds its in-memory document search index
when it starts. It does not currently save a separate persistent BM25
index cache.
Known limitations
- BM25 is keyword-based retrieval. It may miss relevant passages when
  a question uses very different wording from the document.
- Scanned PDFs require OCR before text can be extracted.
- The assistant can still produce incorrect or incomplete answers.
  Verify important claims against original documents.
- In strict document mode, answers are limited to the passages
  retrieved for the current question.
- The chat interface displays the conversation, but the current
  generation code sends the current question and retrieved context
  rather than the full earlier chat history to the model.
- Model performance and speed depend on the selected model and
  available CPU, RAM, and GPU resources.
Troubleshooting
The model downloads but fails to load - Confirm that all
dependencies installed successfully. - Check available disk space and
RAM. - Try the default 1.5B model before attempting a larger model.

CUDA is unavailable - Confirm that the installed PyTorch build
supports CUDA. - Install the appropriate PyTorch build from
https://pytorch.org/get-started/locally/. - Re-run the CUDA availability
check shown above.

Documents are not appearing in answers - Confirm the file is in the
selected document folder. - Confirm its extension is supported. - Click
Refresh Index. - Check whether the PDF contains selectable text. -
Try a question that uses key terms found in the document.

The application is slow - Try the 0.5B or 1.5B model. - Use a
CUDA-enabled PyTorch installation if you have a compatible NVIDIA GPU. -
Reduce the maximum new-token setting.
Future improvements
Possible future development work:
- Persistent on-disk document index to avoid rebuilding it at every
  launch.
- Semantic/vector search alongside BM25.
- Better OCR support for scanned PDFs.
- Conversation memory that deliberately includes relevant earlier
  turns.
- Export answers and citations to PDF or DOCX.
- Improved packaging and installer for Windows.
- Automated tests for document parsing, retrieval, and answer
  generation.
