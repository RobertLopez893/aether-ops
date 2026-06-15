FROM node:20-slim

WORKDIR /app

COPY package.json package-lock.json* ./

RUN npm install

COPY . .

# Expose Vite's default port
EXPOSE 5173

# Start the dev server with host binding so it's accessible outside the container
CMD ["npm", "run", "dev", "--", "--host"]
