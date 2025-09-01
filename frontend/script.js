// This single event listener wraps all the code to ensure the DOM is fully loaded before we try to access any elements.
document.addEventListener('DOMContentLoaded', () => {
    // --- Configuration & State ---
    const API_BASE_URL = 'http://127.0.0.1:8000';
    let state = {
        query: '',
        page: 1,
        limit: 25,
        sort: 'date_desc',
        totalPages: 1,
    };

    // --- DOM Elements ---
    // Search & Results View
    const searchForm = document.getElementById('search-form');
    const searchInput = document.getElementById('search-input');
    const sortSelect = document.getElementById('sort-select');
    const limitSelect = document.getElementById('limit-select');
    const loader = document.getElementById('loader');
    const resultsInfo = document.getElementById('results-info');
    const tableBody = document.getElementById('results-body');
    const paginationContainer = document.getElementById('pagination-container');
    const noResults = document.getElementById('no-results');
    

    // Detail View
    const searchView = document.getElementById('search-view');
    const detailView = document.getElementById('detail-view');
    const backButton = document.getElementById('back-button');
    const patentDetailsContainer = document.getElementById('patent-details');
    

    // Chatbot View
    const chatbotContainer = document.getElementById('chatbot-container');
    const chatbotBody = document.getElementById('chatbot-body');
    const chatbotToggle = document.getElementById('chatbot-toggle');
    const chatMessages = document.getElementById('chat-messages');
    const chatInput = document.getElementById('chat-input');
    const chatSend = document.getElementById('chat-send');

    // --- Helper Functions ---
    const showLoader = (show) => loader.classList.toggle('hidden', !show);

    const highlightKeywords = (text, query) => {
        if (!query || !text) return text;
        const escapedQuery = query.replace(/[-\/\\^$*+?.()|[\]{}]/g, '\\$&');
        const regex = new RegExp(escapedQuery.split(' ').join('|'), 'gi');
        return text.replace(regex, (match) => `<mark>${match}</mark>`);
    };

    // --- Core Search & Render Logic ---
    const fetchAndRenderResults = async () => {
        if (!state.query) return;

        showLoader(true);
        tableBody.innerHTML = '';
        noResults.classList.add('hidden');
        paginationContainer.innerHTML = '';
        resultsInfo.innerHTML = '';

        try {
            const url = `${API_BASE_URL}/search?query=${encodeURIComponent(state.query)}&limit=${state.limit}&page=${state.page}&sort=${state.sort}`;
            const response = await fetch(url);

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || `HTTP error! status: ${response.status}`);
            }
            const data = await response.json();

            state.totalPages = data.total_pages;

            if (data.patents && data.patents.length > 0) {
                renderTable(data.patents);
                updatePagination(data);
            } else {
                noResults.classList.remove('hidden');
            }
        } catch (error) {
            console.error('Fetch failed:', error);
            resultsInfo.textContent = `An error occurred while fetching data: ${error.message}`;
        } finally {
            showLoader(false);
        }
    };

    const renderTable = (patents) => {
        patents.forEach(patent => {
            const row = document.createElement('tr');
            row.dataset.pubNo = patent.publication_number; // For click event and chatbot context

            const titleHtml = highlightKeywords(patent.title || 'N/A', state.query);
            const abstractHtml = highlightKeywords(patent.abstract || 'N/A', state.query);

            row.innerHTML = `
                <td>${patent.publication_number}</td>
                <td>${titleHtml}</td>
                <td>${patent.publication_date ? new Date(patent.publication_date).toLocaleDateString() : 'N/A'}</td>
                <td>${patent.assignees?.join(', ') || 'N/A'}</td>
                <td>${patent.expiry_date ? new Date(patent.expiry_date).toLocaleDateString() : 'N/A'}</td>
                <td class="abstract-cell">${abstractHtml}</td>
            `;
            tableBody.appendChild(row);
        });
    };

    const displayPatentDetail = (patent) => {
        // Store the ID on the container so the chatbot can find it
        patentDetailsContainer.dataset.pubNo = patent.publication_number;

        const titleHtml = highlightKeywords(patent.title || 'No Title Available', state.query);
        const abstractHtml = highlightKeywords(patent.abstract || 'Not available.', state.query);
        const claimsHtml = highlightKeywords(patent.claims || 'Not available.', state.query);
        const descriptionHtml = highlightKeywords(patent.description?.substring(0, 2000) || 'Not available.', state.query); // Truncate long descriptions

        patentDetailsContainer.innerHTML = `
            <h2>${titleHtml}</h2>
            <p><strong>Publication Number:</strong> ${patent.publication_number}</p>
            <p><strong>Publication Date:</strong> ${patent.publication_date ? new Date(patent.publication_date).toLocaleDateString() : 'N/A'}</p>
            <p><strong>Estimated Expiry Date:</strong> ${patent.expiry_date ? new Date(patent.expiry_date).toLocaleDateString() : 'N/A'}</p>
            
            <h3>Inventors</h3>
            <ul>${patent.inventors?.map(i => `<li>${i}</li>`).join('') || '<li>N/A</li>'}</ul>
            
            <h3>Assignees</h3>
            <ul>${patent.assignees?.map(a => `<li>${a}</li>`).join('') || '<li>N/A</li>'}</ul>

            <h3>Abstract</h3>
            <p>${abstractHtml}</p>

            <h3>Claims</h3>
            <p>${claimsHtml}</p>

            <h3>Description (Excerpt)</h3>
            <p>${descriptionHtml}...</p>
        `;
        searchView.classList.add('hidden');
        detailView.classList.remove('hidden');

        // --- CHANGE 1: SHOW THE CHATBOT ---
        // When the detail view is shown, also show the chatbot.
        chatbotContainer.classList.remove('hidden');
    };

    const updatePagination = (data) => {
        const { total_results, page, limit, total_pages } = data;
        if (!total_pages || total_pages <= 1) {
            paginationContainer.innerHTML = '';
            resultsInfo.textContent = `Showing ${total_results} of ${total_results} results.`;
            return;
        };

        const start = (page - 1) * limit + 1;
        const end = Math.min(page * limit, total_results);
        resultsInfo.textContent = `Showing ${start}-${end} of ${total_results} results.`;

        const prevButton = document.createElement('button');
        prevButton.textContent = 'Previous';
        prevButton.disabled = page === 1;
        prevButton.addEventListener('click', () => { state.page--; fetchAndRenderResults(); });

        const nextButton = document.createElement('button');
        nextButton.textContent = 'Next';
        nextButton.disabled = page === total_pages;
        nextButton.addEventListener('click', () => { state.page++; fetchAndRenderResults(); });
        
        const pageInfo = document.createElement('span');
        pageInfo.textContent = `Page ${page} of ${total_pages}`;

        paginationContainer.innerHTML = '';
        paginationContainer.append(prevButton, pageInfo, nextButton);
    };

    // --- Chatbot Logic ---
    const addMessage = (text, sender) => {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}`;
        // To render newlines from the bot, we can use innerText
        messageDiv.innerText = text;
        chatMessages.appendChild(messageDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    };

    const handleSendMessage = async () => {
        const question = chatInput.value.trim();
        if (!question) return;

        addMessage(question, 'user');
        chatInput.value = '';
        addMessage('Thinking...', 'bot bot-loading'); // Use two classes for easy selection

        let requestBody = {};
        const isDetailView = !detailView.classList.contains('hidden');

        if (isDetailView) {
            const currentPatentId = patentDetailsContainer.dataset.pubNo;
            if (currentPatentId) {
                requestBody = { question, patent_id: currentPatentId };
            }
        } else {
            const patentIds = Array.from(tableBody.querySelectorAll('tr')).map(row => row.dataset.pubNo);
            if (patentIds.length > 0) {
                requestBody = { question, patent_ids: patentIds };
            }
        }

        const loadingMessage = document.querySelector('.bot-loading');

        if (Object.keys(requestBody).length === 0) {
            if(loadingMessage) loadingMessage.remove();
            addMessage("I don't have any patent context. Please perform a search or view a patent's details.", 'bot');
            return;
        }

        try {
            const response = await fetch(`${API_BASE_URL}/chat`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(requestBody)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || 'The AI model failed to respond.');
            }

            const data = await response.json();
            if(loadingMessage) loadingMessage.remove();
            addMessage(data.answer, 'bot');

        } catch (error) {
            console.error('Chatbot fetch error:', error);
            if(loadingMessage) loadingMessage.remove();
            addMessage(`Sorry, I ran into an error: ${error.message}`, 'bot');
        }
    };

    // --- Event Listeners ---
    searchForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const newQuery = searchInput.value.trim();
        if (newQuery) {
            state.query = newQuery;
            state.page = 1;
            fetchAndRenderResults();
        }
    });

    sortSelect.addEventListener('change', () => {
        state.sort = sortSelect.value;
        state.page = 1;
        fetchAndRenderResults();
    });

    limitSelect.addEventListener('change', () => {
        state.limit = parseInt(limitSelect.value, 10);
        state.page = 1;
        fetchAndRenderResults();
    });

    tableBody.addEventListener('click', async (e) => {
        const row = e.target.closest('tr');
        if (!row || !row.dataset.pubNo) return;
        
        const pubNo = row.dataset.pubNo;
        showLoader(true);
        try {
            const response = await fetch(`${API_BASE_URL}/patent/${pubNo}`);
            const data = await response.json();
            displayPatentDetail(data);
        } catch (error) {
            console.error('Error fetching detail:', error);
            alert('Could not fetch patent details.');
        } finally {
            showLoader(false);
        }
    });

    backButton.addEventListener('click', () => {
        detailView.classList.add('hidden');
        searchView.classList.remove('hidden');

        // --- CHANGE 2: HIDE THE CHATBOT ---
        // When returning to the search view, hide the chatbot again.
        chatbotContainer.classList.add('hidden');
    });

    // Chatbot Event Listeners
    chatSend.addEventListener('click', handleSendMessage);
    chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            handleSendMessage();
        }
    });

    chatbotToggle.addEventListener('click', () => {
        const isHidden = chatbotBody.style.display === 'none';
        chatbotBody.style.display = isHidden ? 'flex' : 'none';
        chatbotToggle.textContent = isHidden ? '-' : '+';
    });
});