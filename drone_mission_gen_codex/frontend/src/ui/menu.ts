export interface MenuItem {
  label: string;
  sub?: string;
  icon?: string;
  destructive?: boolean;
  disabled?: boolean;
  action: () => void;
}

export interface MenuSection {
  title?: string;
  items: MenuItem[];
}

interface OpenOptions {
  anchor: HTMLElement;
  sections: MenuSection[];
  align?: "left" | "right";
}

let activeMenu: HTMLDivElement | null = null;

export function openMenu(opts: OpenOptions): void {
  closeMenu();
  const menu = document.createElement("div");
  menu.className = "popoverMenu";
  menu.role = "menu";
  menu.innerHTML = opts.sections.map((section) => `
    ${section.title ? `<h4>${escape(section.title)}</h4>` : ""}
    <div role="group">
      ${section.items.map((item, i) => `
        <button class="toolItem ${item.destructive ? "danger" : ""}" role="menuitem" data-section="${opts.sections.indexOf(section)}" data-item="${i}" ${item.disabled ? "disabled" : ""}>
          <span class="toolIcon">${item.icon ?? "•"}</span>
          <span class="toolBody">
            <span class="toolTitle">${escape(item.label)}</span>
            ${item.sub ? `<span class="toolSub">${escape(item.sub)}</span>` : ""}
          </span>
        </button>
      `).join("")}
    </div>
  `).join("");
  document.body.appendChild(menu);

  // Position relative to the anchor
  const rect = opts.anchor.getBoundingClientRect();
  menu.style.top = `${rect.bottom + 8}px`;
  if (opts.align === "left") {
    menu.style.left = `${rect.left}px`;
  } else {
    menu.style.right = `${window.innerWidth - rect.right}px`;
  }

  // Wire actions
  menu.querySelectorAll<HTMLButtonElement>("button[role='menuitem']").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sIdx = Number(btn.dataset.section);
      const iIdx = Number(btn.dataset.item);
      closeMenu();
      opts.sections[sIdx].items[iIdx].action();
    });
  });

  activeMenu = menu;
  // Close when clicking outside
  setTimeout(() => {
    const handler = (e: MouseEvent) => {
      const t = e.target as HTMLElement;
      if (menu.contains(t) || opts.anchor.contains(t)) return;
      closeMenu();
      document.removeEventListener("mousedown", handler);
    };
    document.addEventListener("mousedown", handler);
  }, 0);
}

export function closeMenu(): void {
  if (activeMenu) {
    activeMenu.remove();
    activeMenu = null;
  }
}

function escape(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]!));
}
