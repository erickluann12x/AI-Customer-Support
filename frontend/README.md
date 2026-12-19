# Relay

Interface de atendimento em React, TypeScript, Vite e Tailwind CSS.

Ambiente validado: Node 24.18.0 e npm 11.16.0.

Com o FastAPI em http://127.0.0.1:8000, execute nesta pasta

    npm ci
    npm run dev

Use npm run build para gerar dist/ e npm run preview para conferir o build localmente. O Vite encaminha /support/message ao FastAPI no desenvolvimento e na prévia. Ao servir o build, encaminhe esse caminho ao backend na mesma origem.

As conversas ficam na memória da aba até recarregar a página. Cada envio transmite somente a mensagem atual, conforme o contrato de POST /support/message.
