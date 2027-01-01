import gradio as gr

from rag import answer


def ask(question):
    if not question.strip():
        return "Please enter a question.", ""
    ans, hits = answer(question)
    sources = "\n\n".join(f"{src}\n{text[:250]}..." for text, src in hits)
    return ans, sources


demo = gr.Interface(
    fn=ask,
    inputs=gr.Textbox(label="Question", placeholder="How long does a refund take?"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Retrieved sources")],
    title="Payments Support Assistant (RAG)",
    description="Answers questions from a set of synthetic payments support documents.",
)

if __name__ == "__main__":
    demo.launch()
