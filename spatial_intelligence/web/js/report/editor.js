/* Small WYSIWYG surface for markdown blocks: contenteditable + round-trip. */

const BLOCK_TAGS = new Set(["P", "DIV", "H1", "H2", "H3", "H4", "UL", "OL", "LI", "BLOCKQUOTE", "PRE", "HR"]);

function clean(root) {
  const clone = root.cloneNode(true);
  for (const node of clone.querySelectorAll("script,style,iframe,object,embed,link,meta")) {
    node.remove();
  }
  for (const node of clone.querySelectorAll("*")) {
    for (const attr of [...node.attributes]) {
      if (attr.name.toLowerCase().startsWith("on")) node.removeAttribute(attr.name);
      if (attr.name === "href" && !/^(https?:|mailto:|#|\/)/i.test(attr.value)) {
        node.removeAttribute("href");
      }
    }
  }
  return clone;
}

function inline(node) {
  if (node.nodeType === Node.TEXT_NODE) return node.nodeValue || "";
  if (node.nodeType !== Node.ELEMENT_NODE) return "";
  const text = [...node.childNodes].map(inline).join("");
  switch (node.tagName) {
    case "STRONG":
    case "B":
      return text.trim() ? `**${text}**` : "";
    case "EM":
    case "I":
      return text.trim() ? `*${text}*` : "";
    case "CODE":
      return text.trim() ? "`" + text + "`" : "";
    case "A": {
      const href = node.getAttribute("href");
      return href && text.trim() ? `[${text}](${href})` : text;
    }
    case "BR":
      return "\n";
    default:
      return text;
  }
}

function blocks(node, depth = 0) {
  const out = [];
  const flushInline = [];
  const pushInline = () => {
    if (!flushInline.length) return;
    out.push(flushInline.join("").trim());
    flushInline.length = 0;
  };
  for (const child of node.childNodes) {
    if (child.nodeType === Node.ELEMENT_NODE && BLOCK_TAGS.has(child.tagName)) {
      pushInline();
      const text = inline(child).trim();
      switch (child.tagName) {
        case "H1":
        case "H2":
        case "H3":
        case "H4":
          out.push("#".repeat(Number(child.tagName[1])) + " " + text);
          break;
        case "UL":
        case "OL":
          for (const item of child.querySelectorAll(":scope > li")) {
            out.push("- " + inline(item).trim());
          }
          break;
        case "LI":
          out.push("- " + text);
          break;
        case "BLOCKQUOTE":
          out.push(text.split("\n").map((line) => "> " + line).join("\n"));
          break;
        case "PRE":
          out.push("```\n" + (child.textContent || "").replace(/\n$/, "") + "\n```");
          break;
        case "HR":
          out.push("---");
          break;
        default:
          if (text) out.push(text);
      }
    } else {
      flushInline.push(inline(child));
    }
  }
  pushInline();
  return out.filter((part) => part !== "");
}

export function htmlToMarkdown(root) {
  const clone = clean(root);
  return blocks(clone).join("\n\n").replace(/\n{3,}/g, "\n\n").trim();
}

export function toolbar(onCommand) {
  const bar = document.createElement("div");
  bar.className = "md-toolbar";
  for (const [label, command, value, title] of [
    ["B", "bold", null, "Bold"],
    ["I", "italic", null, "Italic"],
    ["H2", "formatBlock", "h2", "Heading"],
    ["•", "insertUnorderedList", null, "Bullet list"],
    ["1.", "insertOrderedList", null, "Numbered list"],
    ["“", "formatBlock", "blockquote", "Quote"],
    ["↗", "createLink", null, "Link"],
  ]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.title = title;
    button.addEventListener("mousedown", (event) => event.preventDefault());
    button.addEventListener("click", () => {
      if (command === "createLink") {
        const href = window.prompt("Link URL");
        if (href) document.execCommand(command, false, href);
      } else {
        document.execCommand(command, false, value);
      }
      if (onCommand) onCommand();
    });
    bar.append(button);
  }
  return bar;
}
