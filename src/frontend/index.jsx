import React, { useState } from 'react';
import ForgeReconciler, {
  Box,
  Stack,
  Inline,
  Text,
  Heading,
  Button,
  Textfield,
  SectionMessage,
  Lozenge
} from '@forge/react';

const App = () => {
  const [activeTab, setActiveTab] = useState('link');
  const [url, setUrl] = useState('');
  const [result, setResult] = useState('');

  const scanLink = () => {
    if (!url.trim()) {
      setResult('Please enter a URL to scan.');
      return;
    }

    setResult('URL submitted. Connect your AI backend to analyze it.');
  };

  const scanImage = () => {
    setResult(
      'Image scanning UI is ready. Connect an image upload component and your AI backend.'
    );
  };

  return (
    <Box padding="space.300">
      <Stack space="space.300">

        {/* Header */}
        <Inline spread="space-between" alignBlock="center">
          <Stack space="space.050">
            <Heading size="xlarge">
              🛡 ThreadShield
            </Heading>
            <Text>
              AI-Powered Phishing & Hidden Content Detector
            </Text>
          </Stack>

          <Lozenge appearance="success">
            Scan. Stay Safe.
          </Lozenge>
        </Inline>

        {/* Navigation Tabs */}
        <Inline space="space.100">
          <Button
            appearance={activeTab === 'link' ? 'primary' : 'default'}
            onClick={() => {
              setActiveTab('link');
              setResult('');
            }}
          >
            🔗 Scan Link
          </Button>

          <Button
            appearance={activeTab === 'image' ? 'primary' : 'default'}
            onClick={() => {
              setActiveTab('image');
              setResult('');
            }}
          >
            🖼 Scan Image
          </Button>
        </Inline>

        {/* Link Scanner */}
        {activeTab === 'link' && (
          <Box padding="space.300">
            <Stack space="space.200">
              <Heading size="large">
                Scan a Suspicious Link
              </Heading>

              <Text>
                Enter a URL to check whether it is
                legitimate or a phishing link.
              </Text>

              <Textfield
                name="url"
                placeholder="https://example.com"
                value={url}
                onChange={setUrl}
              />

              <Button
                appearance="primary"
                onClick={scanLink}
              >
                🔍 Scan Link
              </Button>
            </Stack>
          </Box>
        )}

        {/* Image Scanner */}
        {activeTab === 'image' && (
          <Box padding="space.300">
            <Stack space="space.200">
              <Heading size="large">
                Upload an Image to Scan
              </Heading>

              <Text>
                Check if the image contains hidden content
                like code, steganography or malicious data.
              </Text>

              <Box padding="space.300">
                <Stack space="space.200" alignInline="center">
                  <Text>🖼️</Text>

                  <Heading size="medium">
                    Choose an Image
                  </Heading>

                  <Text>
                    Supported formats: JPG, PNG, WebP
                  </Text>

                  <Button
                    appearance="primary"
                    onClick={scanImage}
                  >
                    Choose Image
                  </Button>

                  <Text color="secondary">
                    Maximum size: 5 MB
                  </Text>
                </Stack>
              </Box>
            </Stack>
          </Box>
        )}

        {/* Scan Results */}
        <Box padding="space.300">
          <Stack space="space.200">
            <Heading size="large">
              Scan Results
            </Heading>

            {result ? (
              <SectionMessage appearance="information">
                <Text>{result}</Text>
              </SectionMessage>
            ) : (
              <SectionMessage appearance="information">
                <Stack space="space.100" alignInline="center">
                  <Text>🛡️</Text>
                  <Heading size="medium">
                    Your scan result will appear here
                  </Heading>
                  <Text>
                    Submit a link or image and let
                    ThreadShield analyze it for hidden threats.
                  </Text>
                </Stack>
              </SectionMessage>
            )}
          </Stack>
        </Box>

        {/* Security Notice */}
        <SectionMessage appearance="information">
          <Text>
            Stay alert! Even a normal-looking image can
            contain hidden data.
          </Text>
        </SectionMessage>

      </Stack>
    </Box>
  );
};

ForgeReconciler.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
