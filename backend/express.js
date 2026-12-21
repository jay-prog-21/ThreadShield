
const express = require("express");
const cors = require("cors");
const multer = require("multer");

const app = express();

const PORT = process.env.PORT || 5001;

const IMAGE_API = process.env.IMAGE_API_URL;
const URL_API = process.env.URL_API_URL;

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

const allowedOrigins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "https://1kailf2-29xltq74bo-kuln9hz5y--1l9m2ow-25ob6494o4-ob86qhef2.cdn.prod.atlassian-dev.net"
];

app.use(cors({
    origin: (origin, callback) => {
        // Allow requests without an Origin header (server-to-server).
        if (!origin || allowedOrigins.includes(origin)) {
            return callback(null, true);
        }

        return callback(new Error("Origin not allowed by CORS"));
    },
    credentials: true
}));

app.use(express.json({ limit: "1mb" }));

const upload = multer({
    storage: multer.memoryStorage(),
    limits: {
        fileSize: MAX_UPLOAD_BYTES
    }
});

// Main health check
app.get("/", (req, res) => {
    res.json({
        success: true,
        message: "ThreadShield Express Gateway is running"
    });
});

// Image service health
app.get("/api/v1/health/image", async (req, res) => {
    try {
        const response = await fetch(`${IMAGE_API}/health`);
        const data = await response.json();

        res.status(response.status).json(data);
    } catch {
        res.status(503).json({
            success: false,
            message: "Image detection service unavailable"
        });
    }
});

// URL service health
app.get("/api/v1/health/url", async (req, res) => {
    try {
        const response = await fetch(`${URL_API}/health`);
        const data = await response.json();

        res.status(response.status).json(data);
    } catch {
        res.status(503).json({
            success: false,
            message: "URL detection service unavailable"
        });
    }
});

// Image scanning
app.post(
    "/api/v1/scan/image",
    upload.single("file"),
    async (req, res) => {
        try {
            if (!req.file) {
                return res.status(400).json({
                    success: false,
                    message: "Please upload an image."
                });
            }

            const formData = new FormData();

            formData.append(
                "file",
                new Blob([req.file.buffer], {
                    type: req.file.mimetype
                }),
                req.file.originalname
            );

            const response = await fetch(
                `${IMAGE_API}/api/v1/scan/image`,
                {
                    method: "POST",
                    body: formData,
                    signal: AbortSignal.timeout(120000)
                }
            );

            const data = await response.json();

            return res.status(response.status).json(data);

        } catch (error) {
            console.error("Image scan error:", error.message);

            return res.status(502).json({
                success: false,
                message: "Unable to communicate with image detector."
            });
        }
    }
);

// URL scanning
app.post("/api/v1/scan/url", async (req, res) => {
    try {
        const response = await fetch(
            `${URL_API}/predict`,
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(req.body),
                signal: AbortSignal.timeout(120000)
            }
        );

        const data = await response.json();

        return res.status(response.status).json(data);

    } catch (error) {
        console.error("URL scan error:", error.message);

        return res.status(502).json({
            success: false,
            message: "Unable to communicate with URL detector."
        });
    }
});

// Handle oversized image uploads
app.use((error, req, res, next) => {
    if (error instanceof multer.MulterError &&
        error.code === "LIMIT_FILE_SIZE") {
        return res.status(413).json({
            success: false,
            message: "Maximum image size is 10 MB."
        });
    }

    return res.status(500).json({
        success: false,
        message: "Internal server error."
    });
});

app.listen(PORT, () => {
    console.log(`ThreadShield Gateway running at http://localhost:${PORT}`);
});
