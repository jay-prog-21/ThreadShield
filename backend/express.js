
const express = require("express");
const cors = require("cors");
const multer = require("multer");

const app = express();

const PORT = process.env.PORT || 5001;

const IMAGE_API = process.env.IMAGE_API_URL;
const URL_API = process.env.URL_API_URL;

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const REQUEST_TIMEOUT = 120000;

// --------------------------------------------------
// CORS CONFIGURATION
// --------------------------------------------------

const allowedOrigins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "https://1kailf2-29xltq74bo-kuln9hz5y--1l9m2ow-25ob6494o4-ob86qhef2.cdn.prod.atlassian-dev.net",
    ...(process.env.CORS_ALLOWED_ORIGINS || "")
        .split(",")
        .map((origin) => origin.trim())
        .filter(Boolean)
];

app.use(cors({
    origin: (origin, callback) => {
        if (!origin || allowedOrigins.includes(origin)) {
            return callback(null, true);
        }

        return callback(new Error("Origin not allowed by CORS"));
    },
    credentials: true
}));

app.use(express.json({ limit: "1mb" }));

// --------------------------------------------------
// FILE UPLOAD CONFIGURATION
// --------------------------------------------------

const upload = multer({
    storage: multer.memoryStorage(),
    limits: {
        fileSize: MAX_UPLOAD_BYTES
    }
});

// --------------------------------------------------
// MAIN HEALTH CHECK
// --------------------------------------------------

app.get("/", (req, res) => {
    res.json({
        success: true,
        message: "ThreadShield Express Gateway is running"
    });
});

// --------------------------------------------------
// IMAGE SERVICE HEALTH
// --------------------------------------------------

app.get("/api/v1/health/image", async (req, res) => {
    try {
        if (!IMAGE_API) {
            return res.status(503).json({
                success: false,
                message: "IMAGE_API_URL is not configured."
            });
        }

        const response = await fetch(
            `${IMAGE_API.replace(/\/+$/, "")}/health`,
            {
                signal: AbortSignal.timeout(30000)
            }
        );

        const responseText = await response.text();

        let data;

        try {
            data = JSON.parse(responseText);
        } catch {
            console.error("Image health returned invalid JSON:", responseText.slice(0, 300));

            return res.status(502).json({
                success: false,
                message: "Invalid response from image detector."
            });
        }

        return res.status(response.status).json(data);

    } catch (error) {
        console.error("Image health error:", error);

        return res.status(503).json({
            success: false,
            message: "Image detection service unavailable."
        });
    }
});

// --------------------------------------------------
// URL SERVICE HEALTH
// --------------------------------------------------

app.get("/api/v1/health/url", async (req, res) => {
    try {
        if (!URL_API) {
            return res.status(503).json({
                success: false,
                message: "URL_API_URL is not configured."
            });
        }

        const response = await fetch(
            `${URL_API.replace(/\/+$/, "")}/health`,
            {
                signal: AbortSignal.timeout(30000)
            }
        );

        const responseText = await response.text();

        let data;

        try {
            data = JSON.parse(responseText);
        } catch {
            console.error("URL health returned invalid JSON:", responseText.slice(0, 300));

            return res.status(502).json({
                success: false,
                message: "Invalid response from URL detector."
            });
        }

        return res.status(response.status).json(data);

    } catch (error) {
        console.error("URL health error:", error);

        return res.status(503).json({
            success: false,
            message: "URL detection service unavailable."
        });
    }
});

// --------------------------------------------------
// IMAGE SCANNING
// --------------------------------------------------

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

            if (!IMAGE_API) {
                throw new Error("IMAGE_API_URL is not configured.");
            }

            const upstreamUrl =
                `${IMAGE_API.replace(/\/+$/, "")}/api/v1/scan/image`;

            const formData = new FormData();

            formData.append(
                "file",
                new Blob([req.file.buffer], {
                    type: req.file.mimetype
                }),
                req.file.originalname
            );

            console.log("------------------------------------");
            console.log("Image scan request received");
            console.log("Upstream:", upstreamUrl);
            console.log("Filename:", req.file.originalname);
            console.log("File size:", req.file.size);
            console.log("------------------------------------");

            const response = await fetch(upstreamUrl, {
                method: "POST",
                body: formData,
                signal: AbortSignal.timeout(REQUEST_TIMEOUT)
            });

            const responseText = await response.text();

            console.log("Image detector HTTP status:", response.status);
            console.log("Image detector response length:", responseText.length);

            let data;

            try {
                data = JSON.parse(responseText);
            } catch {
                console.error(
                    "Image detector returned invalid JSON:",
                    responseText.slice(0, 500)
                );

                return res.status(502).json({
                    success: false,
                    message: "Image detector returned an invalid response."
                });
            }

            return res.status(response.status).json(data);

        } catch (error) {
            console.error("Image scan error:", error);

            return res.status(502).json({
                success: false,
                message: "Unable to communicate with image detector."
            });
        }
    }
);

// --------------------------------------------------
// URL SCANNING
// --------------------------------------------------

app.post("/api/v1/scan/url", async (req, res) => {
    try {
        if (!URL_API) {
            throw new Error("URL_API_URL is not configured.");
        }

        if (!req.body || typeof req.body.url !== "string" || !req.body.url.trim()) {
            return res.status(400).json({
                success: false,
                message: "Please provide a valid URL."
            });
        }

        const upstreamUrl =
            `${URL_API.replace(/\/+$/, "")}/predict`;

        console.log("------------------------------------");
        console.log("URL scan request received");
        console.log("Upstream:", upstreamUrl);
        console.log("------------------------------------");

        const response = await fetch(upstreamUrl, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(req.body),
            signal: AbortSignal.timeout(REQUEST_TIMEOUT)
        });

        const responseText = await response.text();

        console.log("URL detector HTTP status:", response.status);
        console.log("URL detector response length:", responseText.length);

        let data;

        try {
            data = JSON.parse(responseText);
        } catch {
            console.error(
                "URL detector returned invalid JSON:",
                responseText.slice(0, 500)
            );

            return res.status(502).json({
                success: false,
                message: "URL detector returned an invalid response."
            });
        }

        return res.status(response.status).json(data);

    } catch (error) {
        console.error("URL scan error:", error);

        return res.status(502).json({
            success: false,
            message: "Unable to communicate with URL detector."
        });
    }
});

// --------------------------------------------------
// GLOBAL ERROR HANDLER
// --------------------------------------------------

app.use((error, req, res, next) => {
    console.error("Gateway middleware error:", error);

    if (error instanceof multer.MulterError) {
        if (error.code === "LIMIT_FILE_SIZE") {
            return res.status(413).json({
                success: false,
                message: "Maximum image size is 10 MB."
            });
        }

        return res.status(400).json({
            success: false,
            message: "Image upload failed."
        });
    }

    if (error.message === "Origin not allowed by CORS") {
        return res.status(403).json({
            success: false,
            message: "Origin not allowed."
        });
    }

    return res.status(500).json({
        success: false,
        message: "Internal server error."
    });
});

// --------------------------------------------------
// START SERVER
// --------------------------------------------------

app.listen(PORT, () => {
    console.log(`ThreadShield Gateway running on port ${PORT}`);

    console.log("Image API configured:", Boolean(IMAGE_API));
    console.log("URL API configured:", Boolean(URL_API));
});
