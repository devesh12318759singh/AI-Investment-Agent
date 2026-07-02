const express = require('express');
const cors = require('cors');
const axios = require('axios');

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static(__dirname));

// Pipe event streaming directly from Python microservice downstream to the web browser client
app.post('/api/gateway', async (req, res) => {
    try {
        res.setHeader('Content-Type', 'text/event-stream');
        res.setHeader('Cache-Control', 'no-cache');
        res.setHeader('Connection', 'keep-alive');

        const pythonResponse = await axios({
            method: 'post',
            url: 'http://127.0.0.1:8000/api/chat',
            data: req.body,
            responseType: 'stream'
        });

        pythonResponse.data.on('data', (chunk) => {
            res.write(chunk);
        });

        pythonResponse.data.on('end', () => {
            res.end();
        });

    } catch (error) {
        console.error("Gateway Pipeline Error:", error.message);
        res.status(500).write(`data: ${JSON.stringify({type: 'error', msg: 'Core crash'})}\n\n`);
        res.end();
    }
});

app.listen(3000, () => {
    console.log("🚀 Premium Web Gateway running on http://localhost:3000");
});